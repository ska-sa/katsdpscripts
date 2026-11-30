#!/usr/bin/env python
# Observation script for MeerKAT's Solar observation mode. 

# Imports
import time
import numpy as np
import astrokat
from astrokat.utility import timestamp2datetime
from astrokat import (read_yaml, targets)
from katcorelib.observe import (standard_script_options, verify_and_connect,
                                collect_targets, start_session, user_logger)


# Timing constants for noise diode pattern setup and attenuation changes
ND_PATTERN_LEAD_TIME = 5.0
TELSTATE_WAIT_TIME = 300.0
ATT_WAIT_TIME = 15
# Band-mean receiver SEFD estimate.
receiver_sefd = {'u': 560.0, 'l': 440.0, 's': 300}
# Max attenuation setting
max_att_setting_dB = 63


# Set up standard script options
usage = "%prog [options] <'YAML file'>"
description = 'Perform observation as per specified YAML file (**required**).'
parser = standard_script_options(usage=usage, description=description)
# Set default value for any option (both standard and experiment-specific options)
parser.set_defaults(description='Solar Observation',
                    nd_params='off', quorum=0.9)
# Parse the command line
opts, args = parser.parse_args()

# unpack observation from observation plan
if len(args) == 0:
    raise ValueError("Please specify observation parameter via a YAML file.")
obs_plan_params = read_yaml(args[0])
    

# ensure sessions has the YAML horizon value if given
if "horizon" in obs_plan_params:
    opts.horizon = obs_plan_params["horizon"]
else:
    opts.horizon = 15.0  # deg above horizon default
# Read target lists
for obs_dict in obs_plan_params['observation_loop']:
    start_ts = timestamp2datetime(time.time())  
    if "durations" in obs_plan_params:
        obs_time_info = obs_plan_params["durations"]
        if "start_time" in obs_time_info:
            start_ts = obs_time_info["start_time"]
    mkat = astrokat.Observatory(datetime=start_ts)
    # targets.read expects 'special=' instead of 'radec=' as coordinate type
    # for special targets.
    obs_targets = targets.read(obs_dict["target_list"],
                               observer=mkat.observer)
    obs_dict['target_list'] = obs_targets
# Read global noise diode parameters
nd_cycle_length = obs_plan_params['solar_track']['nd_cycle_length']
nd_on_fraction = obs_plan_params['solar_track']['nd_on_fraction']   
# Read band
band = obs_plan_params['instrument']['band']
# Read solar flux
solar_flux_sfu = obs_plan_params['solar_track']['quiet_solar_flux_density']
solar_flux = 10000.0*solar_flux_sfu
# Compute required relative attenuation for observing Sun at nominal ADC input power
solar_att_dB = int(np.round(10*np.log10((solar_flux+receiver_sefd[band])/receiver_sefd[band])))


# Check options and build KAT configuration, connecting to proxies and devices
with verify_and_connect(opts) as kat:
       
    # Start capture session
    with start_session(kat, **vars(opts)) as session:
            
        # INIT
        session.standard_setup(**vars(opts))               
        
        # Start SDP capture.  
        session.capture_start()
        
        # Read the nominal (start-up) attenuation values of each input
        user_logger.info("Reading nominal attenuation values.")
        nominal_att = {}
        for pol in ['v', 'h']: 
            for ant in kat.ants:
                sensor = "dig_%s_band_rfcu_%spol_attenuation" % (band, pol)
                nominal_att[ant.name+pol] = ant.sensor[sensor].get_value() 

        # Read noise diode parameters    
        user_logger.info("Reading noise diode parameters. Waiting for telstate info...")
        try:
            # Wait for telstate dictionary keys to appear
            session.telstate.wait_key('sdp_l0_int_time', timeout=TELSTATE_WAIT_TIME)
            session.telstate.wait_key('sdp_l0_sync_time', timeout=TELSTATE_WAIT_TIME)
            session.telstate.wait_key('sdp_l0_first_timestamp', timeout=TELSTATE_WAIT_TIME)
            # Dump period - available after INIT.
            dump_period = session.telstate['sdp_l0_int_time']  
            # First timestamp - available after capture start.
            t0 = session.telstate['sdp_l0_sync_time'] + session.telstate['sdp_l0_first_timestamp']
            # Adjusting timestamp to be time at start of first dump
            t0 -= dump_period/2.0
            # Print synchronisation parameters
            user_logger.info("SDP dump period: {} sec".format(dump_period))
            user_logger.info("First SDP timestamp: {} sec, current timestamp: {} sec".format(t0, time.time()))    
            nd_cycle_length = np.round(nd_cycle_length/dump_period)*dump_period 
        except Exception as err:
            user_logger.warning("Telstate read error: %s", err)
            user_logger.info("Noise diode synchronisation parameters not set.")
            dump_period = 1.0/obs_plan_params['instrument']['dump_rate']
            nd_cycle_length = np.round(nd_cycle_length/dump_period)*dump_period
            t0 = time.time()
            
        # Variables for observation report
        targets_observed, obs_report = [], []     
    
        # Iterate over astrokat observation loops
        nr_obs_loops = len(obs_plan_params["observation_loop"])
        nd_state_prev, rel_att_dB_prev = 'off', 0
        for obs_cntr, observation_cycle in enumerate(obs_plan_params["observation_loop"]):
            
            # Print loop info
            if nr_obs_loops > 1:
                user_logger.info("Observation loop {} of {}."
                                 .format(obs_cntr + 1, nr_obs_loops))
                
            # Unpack all target information
            if not ("target_list" in observation_cycle.keys()):
                user_logger.error(
                    "No targets provided - stopping script instead of hanging around"
                )
                continue
            obs_targets = observation_cycle['target_list']
            target_list = obs_targets['target'].tolist()
            # build katpoint catalogues for tidy handling of targets
            catalogue = collect_targets(kat, target_list) 

            # Observe targets within the loop
            for tgt_cntr, ak_tgt in enumerate(obs_targets):
                # Set track parameters
                target = catalogue[ak_tgt['name']]
                track_duration = ak_tgt['duration']
                if ak_tgt['obs_type']=='track_nd':
                    nd_state = 'on'
                    rel_att_dB = 0
                elif ak_tgt['obs_type']=='track_sun':
                    nd_state = 'on'
                    rel_att_dB = solar_att_dB
                else:
                    nd_state = 'off'
                    rel_att_dB = 0
                                
                # Skip scan if target is below horizon.
                if target.azel()[1]*180/np.pi < opts.horizon:
                    user_logger.info('{} is below horizon, skipping.'.format(target.name))
                    continue
              
                # Determine if ND state and attenuation setting should be changed.           
                switch_nd_on = nd_state=='on' and nd_state_prev=='off'
                switch_nd_off = nd_state=='off' and nd_state_prev=='on'           
                change_att = rel_att_dB!=rel_att_dB_prev
        
                # Create a setup scan if required
                if change_att or switch_nd_on or switch_nd_off:
                    # Create appropriate label
                    session_lbl = 'setup: '
                    if change_att:
                        session_lbl += 'attenuation adjust {} dB'.format(rel_att_dB)
                        if (switch_nd_on or switch_nd_off):
                            session_lbl += ', '
                    if switch_nd_on:
                        session_lbl += 'ND on'
                    if switch_nd_off:
                        session_lbl += 'ND off'
                    # Create new scan
                    session.label(session_lbl)
                    
                # Switch on noise diode if required
                if switch_nd_on:
                    n_dumps_from_t0 = np.ceil((time.time() + ND_PATTERN_LEAD_TIME - t0)/dump_period)
                    timestamp = t0 + n_dumps_from_t0*dump_period
                    session.ants.req.dig_noise_source(timestamp, nd_on_fraction, nd_cycle_length)
                    # Wait for noise diode activation before proceeding
                    wait_time = timestamp - time.time()
                    if wait_time>0:
                    	user_logger.info("Sleeping {} sec for noise diode activation".format(wait_time))
                    	time.sleep(wait_time)
                    user_logger.info('Noise diode firing enabled.')
                    
                # Switch off noise diode if required
                if switch_nd_off:
                    session.ants.req.dig_noise_source('now', 0)
                    wait_time = ND_PATTERN_LEAD_TIME
                    user_logger.info("Sleeping {} sec for noise diode deactivation".format(wait_time))
                    time.sleep(wait_time)
                    user_logger.info('Noise diode firing disabled.')
            
                # Adjust attenuation level if required
                if change_att:
                    user_logger.info("Adjusting relative attenuation to {} dB".format(rel_att_dB))
                    # If intended target is the Sun, first slew to it to avoid
                    # low power levels to digitisers due to high attenuation
                    if target.name=='Sun':
                        session.track(target, duration=0)
                    # Adjust attenuation after lock on Sun.
                    #FIXME potential issues with high attenuation on stragglers.
                    for pol in ['v', 'h']: 
                        for ant in kat.ants:
                            # Adjust attenuator value accordingly
                            atten_new = nominal_att[ant.name+pol] + rel_att_dB
                            if atten_new <= max_att_setting_dB:
                                req_out = ant.req.dig_attenuation(pol, int(atten_new))
                                user_logger.info(ant.name+pol+' result: '+str(req_out))
                            else:
                                # Clip to maximum attenuation setting
                                req_out = ant.req.dig_attenuation(pol, int(max_att_setting_dB))
                                user_logger.warning(ant.name+pol+' clipped to max setting. Result: '+str(req_out))                                
                        # Wait between setting receiver V-pol and H-pol attenuation
                        user_logger.info("Sleeping for {} seconds.".format(ATT_WAIT_TIME))
                        time.sleep(ATT_WAIT_TIME)
                        
                # Track target                                      
                session.label('track')
                if session.track(target, duration=track_duration):
                    targets_observed.append(target.description)
                    # Save scan parameters for obs report printout
                    obs_report.append("{}, {} dB att adjustment, ND {}, duration {} s"
                                      .format(target.name, rel_att_dB, nd_state, 
                                              track_duration))
        
                # Keep track of observation parameters
                nd_state_prev, rel_att_dB_prev = nd_state, rel_att_dB
            
        # Disable ND and reset attenuation at end of observation
        nd_state, rel_att_dB = 'off', 0
       
        # Determine if ND state and attenuation setting should be toggled.           
        switch_nd_off = nd_state=='off' and nd_state_prev=='on'           
        change_att = rel_att_dB!=rel_att_dB_prev
        
        # Create a setup scan if required
        if change_att or switch_nd_off:
            # Create appropriate label
            session_lbl = 'setup: '
            if change_att:
                session_lbl += 'attenuation adjust {} dB'.format(rel_att_dB)
                if switch_nd_off:
                    session_lbl += ', '
            if switch_nd_off:
                session_lbl += 'ND off'
            # Create new scan
            session.label(session_lbl)
                    
        # Switch off noise diode if required
        if switch_nd_off:
            session.ants.req.dig_noise_source('now', 0)
            wait_time = ND_PATTERN_LEAD_TIME
            user_logger.info("Sleeping {} sec for noise diode deactivation".format(wait_time))
            time.sleep(wait_time)
            user_logger.info('Noise diode firing disabled.')
            
        # Adjust attenuation level if required
        if change_att:
            user_logger.info("Resetting attenuation to nominal values")
            for pol in ['v', 'h']: 
                for ant in kat.ants:
                    # Adjust attenuator value accordingly
                    atten_new = nominal_att[ant.name+pol] + rel_att_dB
                    req_out = ant.req.dig_attenuation(pol, int(atten_new))
                    user_logger.info(ant.name+pol+' result: '+str(req_out))
                user_logger.info("Sleeping for {} seconds.".format(ATT_WAIT_TIME))
                time.sleep(ATT_WAIT_TIME)

        # Print out observation summary
        user_logger.info("Targets observed : %d (%d unique)",
                     len(targets_observed), len(set(targets_observed)))
        # Print out observation report:
        user_logger.info("Observed target details:")
        for line in obs_report:
            user_logger.info(line)
            
