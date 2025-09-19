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
    shutil.copy2(src, dst)

# Move hotstart files to collection folder
if sim.hotstart_merge_successful:
    hotstart_files = glob.glob(os.path.join(sim._outdir,'hotstart_*.nc'))
    dst = os.path.join(sim._parentdir,'outputs','Hotstart_Collection')
    for src in hotstart_files:
        shutil.copy2(src, dst)

sim.write_recent()

#------------------------------------------------------------------------------
# Validate model
#------------------------------------------------------------------------------
sim.load_outputs()
sim.validate()

#------------------------------------------------------------------------------
# Send status email
#------------------------------------------------------------------------------
try:
    import yagmail
    # Establish connection
    yag = yagmail.SMTP("txblend.output@gmail.com", oauth2_file="OAuth2.json")
    # Create message body
    contents = ["Simulation status: COMPLETE",""]
    contents.extend("Best performance: %s" % round(sim.stats.df['peak_xcov'].max(),2))
    yag.send(to=["Kyle.Wright@twdb.texas.gov"],
             subject="TEXAS BAYCAST | %s" % sim.time_now.strftime('%Y-%m-%d'),
             contents='\n'.join(contents),
             attachments=['output.txt'])
except Exception as e:
    print(e)
    print("Email attempt unsuccessful")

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