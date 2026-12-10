# Real-world test photos

TrashNet images are all taken against a plain white background, so a high
test-set accuracy does not prove the model works on everyday photos. This
folder holds your own photos of waste items so the model can be checked on
"real-world" images, as described in the project plan.

## 1. Add your photos

Take photos of single waste items (one item per photo) with a phone or camera
and copy them into this folder. Supported formats: `.jpg`, `.jpeg`, `.png`,
`.bmp`, `.webp`. iPhone `.heic` photos must be converted to JPEG first (for
example by setting *Settings > Camera > Formats > Most Compatible*).

**Recommended:** sort the photos into sub-folders named after the correct
class. The prediction script then marks each prediction as correct or wrong
and reports the overall real-world accuracy:

```
samples/real_world/
    cardboard/   cereal_box.jpg
    glass/       jam_jar.jpg
    metal/       drinks_can.jpg
    paper/       newspaper.jpg
    plastic/     water_bottle.jpg
    trash/       crisp_packet.jpg
```

The folder names must be exactly `cardboard`, `glass`, `metal`, `paper`,
`plastic` or `trash`. Photos placed directly in this folder (not in a class
sub-folder) are still classified, just without a correct/wrong verdict.

To test how well the model copes with conditions it never saw in training,
try a mix of photos: plain white backgrounds (similar to TrashNet) as well as
cluttered backgrounds, different lighting, and crushed or dirty items.

## 2. Run the predictions

From the project root, after the model has been trained:

```
python src/predict.py
```

This classifies every photo in `samples/real_world/` and prints the three most
likely classes with their confidence. To keep a record of the results (for
example for the project report), save them to a CSV file:

```
python src/predict.py --csv results/real_world_predictions.csv
```

A single photo, or any other folder, can also be classified:

```
python src/predict.py path/to/photo.jpg
```

Run `python src/predict.py --help` to see every option.
