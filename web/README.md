---
title: LEGO Minifigure Classifier
emoji: 🧱
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Predict a LEGO minifigure's theme from a photo
---

# LEGO minifigure classifier

Upload a photo of a LEGO minifigure and get its most likely theme out of 10: Castle, Collectible Minifigures, DUPLO, Friends, Harry Potter, Holiday & Event, NINJAGO, Star Wars, Super Heroes and Town.

The model was also trained on figures from other themes, so it can answer "Not one of my 10 themes". When it is torn it says "Not sure" and shows the closest theme.

It is a fine-tuned ConvNeXt-Tiny, exported to ONNX with int8 weights, and runs in your browser with ONNX Runtime Web. Photos are never uploaded.

This Space is deployed from the `web/` folder of the GitHub repo. Code, training, evaluation and test results: [github.com/Nurlan-Shabayev/lego-minifigure-classifier](https://github.com/Nurlan-Shabayev/lego-minifigure-classifier)
