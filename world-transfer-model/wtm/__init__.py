"""World-transfer models: two small prototypes of docs/architecture-draft.md, tested on drawn worlds.

worlds     drawn scenes whose counterpart in another world is known (for scoring)
bank       a world outside the model: its entities, how they are found, and the closed-form plan for a scene
tolerance  how far position, size and light may move, chosen at inference
paste      the baseline without learned weights, and the source of proposal B's training inputs
layers     blocks the two models share
token      proposal A: a scene is a list of entities
field      proposal B: a scene is a picture of features
judge      an independent ruler that measures the outputs
training, evaluate   the runs and their scores
"""
