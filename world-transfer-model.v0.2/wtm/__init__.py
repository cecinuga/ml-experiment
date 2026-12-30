"""World Transfer Model v0.2: a toy on photos that tests the architecture of docs/architecture.md, claim by claim.

Reading order: entities.py (what a scene is made of), light.py, pose.py and purpose.py (the InvariantEncoder),
pretrained.py (TransformEncoder and Decoder), nets.py (the WTM), store.py (a world, outside the weights), matching.py
(which entity replaces which), compose.py (position and size), pipeline.py (all of it, for one scene), losses.py and
training.py, evaluate.py. No transformer and no attention, in the trained part or in the pretrained ones: similarities
rank entities and never weigh them.
"""
