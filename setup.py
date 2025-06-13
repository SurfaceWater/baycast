from setuptools import setup, find_packages

with open('README.md') as f:
    LONG_DESCRIPTION = f.read()

setup(
    name = 'baycast',
    version = '0.0.0',
    license = 'MIT',
    description = 'Python wrapper for running the operational Texas BAYCAST forecast model in SCHISM',
    long_description=LONG_DESCRIPTION,
    long_description_content_type = 'text/markdown',
    author = 'Kyle Wright',
    author_email = 'Kyle.Wright@twdb.texas.gov',
    url = 'https://github.com/twdb/baycast',
    packages = find_packages(),
    keywords='hydrodynamic model Texas SCHISM',
    classifiers = [
        'Programming Language :: Python',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Natural Language :: English',
        'Operating System :: OS Independent',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering'
    ],
    install_requires = ['numpy','matplotlib','xarray','pandas','scipy','noaa_coops','dataretrieval','shapely','cmocean','colorcet'],
)
