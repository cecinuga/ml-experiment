"""Semantic image morphing: from a car to a dog through the latent space of a small convolutional beta-VAE.

data         photos in folders, one per domain, and epochs with as many of each
model        encoder, reparameterisation, decoder
losses       the negative ELBO: squared error, optional perceptual term, KL divergence and its warm-up
interpolate  lerp, slerp, and the frames between two pictures
training     one run, recorded in MLflow
evaluate     the quality check: are the endpoints kept, and is the middle more than a cross-fade
pictures     reading a photo, writing a strip or a GIF

The plan this folder follows is docs/specification.md.
"""
