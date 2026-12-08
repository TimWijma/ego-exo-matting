#!/bin/sh
set -e

mkdir -p datasets
cd datasets

echo "Downloading DAVIS-2017 dataset..."
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
unzip DAVIS-2017-trainval-480p.zip
rm DAVIS-2017-trainval-480p.zip

echo "Downloading videomatte_512x288 dataset..."
wget https://robustvideomatting.blob.core.windows.net/eval/videomatte_512x288.tar
tar -xf videomatte_512x288.tar
rm videomatte_512x288.tar