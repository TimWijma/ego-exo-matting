#!/bin/sh
set -e

mkdir -p datasets
cd datasets

echo "Downloading DAVIS-2017 dataset..."
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
unzip DAVIS-2017-trainval-480p.zip
rm DAVIS-2017-trainval-480p.zip