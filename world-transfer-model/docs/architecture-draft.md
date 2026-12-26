# World Definition
Let's define what a *world* is :
A *world* is an homogeneous (under some properties) representation of entities with a specific purpose. 
*e.g A forest, cities or a medieval  village are examples of worlds*

# WTM Definition
A **WTM** is a machine learning model defined as: 
A model able to apply some *transformations* to the input, mantaining some *invariants*, respecting some *requirements*.

In this document we inspect the use of a WTM considering the task of semantic style transfer on images or videos.

Below the set of transformations, invariants and requirements for this use case.
## Transformations
- colors
- shape
## Invariants
- position
- size
- semantic (the purpose of the transformated entities *e.g a Car and a horse-drawn carriage has the same semantic purpose: transport of people*)
- lighting
## Requirements
- coherence between transformation reference (the world they come from)

Each invariant should have a threshold tunable at inference time.

# Architecture
A WTM should have only the capacity to apply the *transformation* properties; To accomplish the goal of respecting *invariants* they should be encoded as losses, so by doing the training, the model should become better at respecting them. -this can be viewed as a regularized approach-.

Requirements should be respected implicitly by the design of the architecture.

## World Representation
There is three big problem of this model:
1. How to choose a specific *world* reference ?
2. How to represent a *world* ? 
3. Where the *world* representation should be stored ?  
4. How to map entities between *input world* and *reference world* ?

### 1. How to choose a specific *world* reference ?
A *world representation* should be choose through an *world reference prompt* like a text prompt, or any other kind of types; the process should be multi-modal.

Embedding the prompt and applying something like cosine similarity, we should be able to choose the best fit *world representation*

### 2. How to represent a *world* ? 
The *world* should be represented as a complete latent space of embeddings of some crucial entities of that world.
The representation should carries for each entity these informations:
- colors
- shape
- semantic purpose

### 3. Where the *world* representation should be stored ?  
The *world* representation shouldn't be represented inside the latent space of the WTM.
Since we want that the model remain relatively small -number of trainable parameters-  we need to store and retrieve the *world representation* outsite, like from a vector database (or another model), is not discussed here. 

### 4. How to map entities between *input world* and *reference world* ?
The entities matching should be done through searching the *world reference entity* that best fit the *semantic purpose* of the input entitiy.
Maybe with a top-k strategy, with **k** runtime configurable.

## Architecture Graph

```mermaid
flowchart TD
	C{Is World Reference Cached ?}
	C --> |Yes| SI
	C --> |No| WFP
	
	WFP[World Reference Prompt] --> ENC_WP[Encoder]
	ENC_WP --> WR[World Retrieval]
	WR --> WRR[World Reference Represenattion]
	WRR --> C
	
	SI[Input Scene] --> ENC_I[Encoder]
	ENC_I --> WI[World Input Representation]
	WI --> WTM[World Transfer Model]
	WRR --> WTM
	WTM --> TWR[Transformed World Representation]
	
	TWR --> DEC[Decoder]
	DEC --> OS[Output Scene]
```
