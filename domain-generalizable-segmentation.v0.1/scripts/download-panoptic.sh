(
  set -e
  cd ../datasets/coco
  curl -fC - --retry 5 -O https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip
  echo "cced6f7f71b7629ddf16f17bbcfab6b2  train2017.zip" | md5sum -c
  unzip -qn train2017.zip
  unzip -qn annotations/panoptic_train2017.zip -d annotations
)