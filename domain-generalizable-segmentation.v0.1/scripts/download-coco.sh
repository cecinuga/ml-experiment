mkdir -p ../datasets/coco
(
  set -e
  cd ../datasets/coco
  base=https://s3.amazonaws.com/images.cocodataset.org
  curl -fC - --retry 5 -O $base/zips/val2017.zip
  curl -fC - --retry 5 -O $base/annotations/panoptic_annotations_trainval2017.zip
  echo "442b8da7639aecaf257c1dceb8ba8c80  val2017.zip" | md5sum -c
  echo "4170db65fc022c9c296af880dbca6055  panoptic_annotations_trainval2017.zip" | md5sum -c
  unzip -qn val2017.zip
  unzip -qn panoptic_annotations_trainval2017.zip 'annotations/*'
  unzip -qn annotations/panoptic_val2017.zip -x '__MACOSX/*' -d annotations
)