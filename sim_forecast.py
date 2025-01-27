#!/usr/bin/env python
"""
Script runs all five bay simulations
"""
import os
import sys
import time
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import txblend
import shutil
import subprocess
import yagmail

#------------------------------------------------------------------------------
# Initialize simulation objects for all five systems, store in a list
#------------------------------------------------------------------------------
allsim = [
    txblend.CCBaySimulation(),
    txblend.CopSASimulation(),
    txblend.MatagSimulation(),
    txblend.GalvSimulation(),
    txblend.SabineSimulation()
]

#------------------------------------------------------------------------------
# Download all forcings
#------------------------------------------------------------------------------
# If forcings downloads fail, try again after 1 min, 30 min, 1 hr, 2 hrs:
wait_times = [60, 1740, 1800, 3600, 0]
for n, t in enumerate(wait_times):
    try:
        # Download forcings for all systems, using dates for first sim as reference
        txblend.NOAA.get_dataset('waterlevels', allsim[0])
        txblend.NOAA.get_dataset('tidepredictions', allsim[0])
        txblend.NOAA.get_dataset('winds', allsim[0])
        txblend.USGS.get_dataset('streamflow', allsim[0])
        txblend.NAM.get_dataset('winds', allsim[0])
        break
    except Exception as e:
        print(e)
        print('Error downloading forcings, trying again in %s seconds' % t)
        time.sleep(t)
else:
    raise RuntimeError('One or more forcings failed to download today.')

#------------------------------------------------------------------------------
# Run all models
#------------------------------------------------------------------------------
# Loop through each system
for sim in allsim:
    # Update input file, process all model forcing information
    sim.preprocess()
    # Actually run the model
    sim.run()
    # Do some file post-processing
    sim.postprocess()

#------------------------------------------------------------------------------
# Backup outputs to midgewater
#------------------------------------------------------------------------------
# Generate paths to all the zip files generated today
currents_files = [os.path.join(txblend.config._gnomedir, '.'.join([s.bay, s.time_now.strftime('%Y%m.%d'), 'zip'])) for s in allsim]
currents_files.extend([os.path.join(txblend.config._gnomedir, '.'.join(['Forcings', allsim[0].time_now.strftime('%Y%m.%d'),'zip']))])
dst1 = r'/var/www/midgewater/html/bays_estuaries/GNOME/'
dst2 = r'/var/www/midgewater/html/bays_estuaries/GNOME/MostRecent/'
try:
    # Remove files currently in MostRecent folder
    output = subprocess.check_output('rm %s*.zip' % dst2, shell=True)
except Exception as e:
    print(e)
# Copy currents files to midgewater folder
for src in currents_files:
    shutil.copy2(src, dst1) # Copy to full GNOME folder
    shutil.copy2(src, dst2) # Copy to MostRecent folder
print('All currents files successfully copied to midgewater')

#------------------------------------------------------------------------------
# Validate all models
#------------------------------------------------------------------------------
# After all models have been run, loop through again for validation
for sim in allsim:
    # Finds validation data and compares to model output
    sim.validate()

#------------------------------------------------------------------------------
# Send status email
#------------------------------------------------------------------------------
try:
    # Establish connection
    yag = yagmail.SMTP("txblend.output@gmail.com", oauth2_file="OAuth2.json")
    today = allsim[0].time_now.strftime('%Y-%m-%d')
    # Create message body
    contents = ["Simulation status: COMPLETE",""]
    contents.extend(["Best performance in %s: %s" % (allsim[n].system, \
        round(allsim[n].stats.df['peak_xcov'].max(),2)) for n in range(len(allsim))])
    # Attach forcings files
    attach = [os.path.join(s._validation_dir,'forcings.jpeg') for s in allsim]
    attach.extend(['output.txt'])
    yag.send(to=["Kyle.Wright@twdb.texas.gov","Melissa.Lupher@twdb.texas.gov","Evan.Turner@twdb.texas.gov"],
             subject="TxBLEND results on %s" % today,
             contents='\n'.join(contents),
             attachments=attach)
except Exception as e:
    print(e)
    print("Email attempt unsuccessful")