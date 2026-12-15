# datasets/art: open-access art by category

The worlds semantic STWM v1.0 learns from: one folder per art category, each holding images named
`<source>-<id>.jpg` and a `SOURCES.csv` that records, for every image, its source, id, title, artist,
date, licence, image URL, landing page and attribution line.

```
art/
  medieval/  renaissance/  baroque/  romanticism/  ukiyo-e/  impressionism/  post-impressionism/
  art-nouveau/  modernism/  surrealism/  retro/  sixties/  eighties/  retro-futurism/  cyberpunk/
```

`../../utils/scripts/get_paintings.py --categories all` fills it (300 images per category by
default); `../../utils/scripts/art_categories.toml` says what each category searches for, in which
years and object types, and can be edited to add categories. An image is never repeated across
categories, and never taken if it is already among the DAVIS training or test paintings or the
benchmark's styles.

Sources: the Art Institute of Chicago and the Cleveland Museum of Art (works marked CC0), and
Openverse for the modern categories, by default only CC0 and the public domain mark. Images under
any other licence (`--licenses`) need the attribution recorded in SOURCES.csv when reused.
