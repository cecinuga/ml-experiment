"""Give the object of one photo the appearance of the object of another, and keep its shape, place and proportions.

    features.py     what VGG16 sees at every place of a photo
    matching.py     which patch of B plays the role of each patch of A, and the copy of those patches into A's layout
    painter.py      the only part that is trained: turns the copied patches into a picture with A's shape
    objects.py      finds the object of a photo, without labels
    transfer.py     two photos in, one photo out; also the slow way, without the painter
    losses.py       "looks like B, built like A"
    data.py, training.py, evaluate.py, config.py
"""
