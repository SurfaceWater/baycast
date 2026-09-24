#!/usr/bin/env python
"""
Script prepares TEXAS BAYCAST simulation
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import baycast
import shutil
import xarray as xr
import glob

#------------------------------------------------------------------------------
# Initialize simulation object
#------------------------------------------------------------------------------
sim = baycast.Simulation()

#------------------------------------------------------------------------------
# Directory management
#------------------------------------------------------------------------------
sim.initialize_dir(True)

#------------------------------------------------------------------------------
# Download all forcings
#------------------------------------------------------------------------------
sim.get_forcings()

#_,u,i = sim.fluvial.sort_gage_IDs('gage_IDs')
#baycast.USGS.get_dataset('streamflow', sim, IDs=u)
#baycast.IBWC.get_dataset('streamflow', sim, IDs=i)
#n,u,_ = sim.fluvial.sort_gage_IDs('temp_IDs')
#baycast.NOAA.get_dataset('temperature', sim, IDs=n)
#baycast.USGS.get_dataset('temperature', sim, IDs=u)

#baycast.GFS.get_dataset('meteorology', sim)

#baycast.HYCOM.get_dataset('ocean', sim)

#------------------------------------------------------------------------------
# Prepare model
#------------------------------------------------------------------------------
sim.preprocess()

#------------------------------------------------------------------------------
# Run the model
#------------------------------------------------------------------------------
sim.run()

#------------------------------------------------------------------------------
# Backup outputs
#------------------------------------------------------------------------------
sim.postprocess()

# Move output products to archive folder
output_files = glob.glob(os.path.join(sim._outdir,'*_*D_*0*.nc'))
dst = os.path.join(sim._parentdir,'outputs','Best_Collection')
for src in output_files:
    shutil.move(src, dst)

# Move hotstart files to collection folder
if sim.hotstart_merge_successful:
    hotstart_files = glob.glob(os.path.join(sim._outdir,'hotstart_*.nc'))
    dst = os.path.join(sim._parentdir,'outputs','Hotstart_Collection')
    for src in hotstart_files:
        shutil.move(src, dst)

try:
    sim.write_recent()
except:
    print('Failed to write recent')
    pass

#------------------------------------------------------------------------------
# Validate model
#------------------------------------------------------------------------------
sim.load_outputs()
#sim.validate()
validation_path = os.path.join(sim._validation_dir, 'statistics_%s.csv' % (
    sim.time_now.strftime('%Y%m%d')))
sim.stats = baycast.validation.Stats(validation_path)
sim.validate_wse_NOAA()
sim.validate_wse_USGS()
sim.validate_currents_NOAA()

#------------------------------------------------------------------------------
# Send status email
#------------------------------------------------------------------------------
try:
    import yagmail
    # Establish connection
    yag = yagmail.SMTP("txblend.output@gmail.com", oauth2_file="OAuth2.json")
    # Create message body
    contents = ["Simulation status: COMPLETE",""]
    contents.extend(["Best performance: %s" % round(sim.stats.df['R2'].max(),2)])
    yag.send(to=["Kyle.Wright@twdb.texas.gov"],
             subject="TEXAS BAYCAST | %s" % sim.time_now.strftime('%Y-%m-%d'),
             contents='\n'.join(contents),
             attachments=['log.txt'])
except Exception as e:
    print(e)
    print("Email attempt unsuccessful")


#------------------------------------------------------------------------------
# Archive run logs
#------------------------------------------------------------------------------
archive_files = [
    ('log.txt', 'log.txt'),
    (os.path.join(sim._simdir, 'outputs', 'mirror.out'), 'mirror.out'),
    (os.path.join(sim._simdir, 'outputs', 'fatal.error'), 'fatal.error')
]

for src, dst_name in archive_files:
    try:
        if os.path.exists(src):
            shutil.copy2(
                src,
                os.path.join(sim._outdir, dst_name)
            )
            print('Archived {}'.format(dst_name))
    except Exception as e:
        print('Failed to archive {}: {}'.format(src, e))

#------------------------------------------------------------------------------
# Create GIFs
#------------------------------------------------------------------------------
products = ['salinity','currents','temperature','wse']

for product in products:
    folder = os.path.join(sim._outdir, product)
    os.makedirs(folder, exist_ok=True)
    sim.animate_outputs(product, folder, interval=1, engine='pillow', delete_files=True)

image_files = glob.glob(os.path.join(sim._outdir,'*','*.gif'))
dst = os.path.join(sim._parentdir,'outputs','images')
for src in image_files:
    shutil.copy2(src, dst)
