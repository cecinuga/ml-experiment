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
A *world representation* should be choose through a *world reference prompt* like a text prompt, or any other kind of types; the process should be multi-modal.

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
## Transformations
This paragraph has the goal to go in detail of how to apply transformations of colors and shape.

First of all let's say that each transformations should be applied in latent space, for this reason we foresee the use of encoders and decoders.

Below are described two different approaches to transform an entire scene:

### 1. Divide et Impera
We intend to use a divide et impera approach: to transform an entire scene, we begin by transforming the individual entities, and then recombine everything.

This approach has the advantage of mantain greater consistency and fidelity for each individual entity, but it introduce some complexities:
1. How to identity entities ?  
2. The final reassembly step required to obtain the complete scene.
3. This approach has linear complexity relative to the number of entities to be transformed.

Using this aproach should foresee the possibility of configure a threshold for hierarchical entity recognition. *e.g Are a parking lot a single entity or the single cars are ?*

A recursive reasoning is not considered in this proposal due the complexity.

Someone might think that an additional layer of complexity could exist, introduced by the need to ensure coherence across the entire scene; 
But since this is a foundamental *requiremet* it should be satisfied by the architecture design, In this proposal this *requirement* is satisfied by the fact that each target entity is choose matching the intrinsical purpose of that object in the input scene, this guarantees that the overall scene has the same purpose. 

### 2. Veni Vidi Vici
In this approach, as suggested by Giulio Cesare, we want consider the entire scene as a single atomic entity, without losing consistency and coherence relatives to single objects in the scene.

The main advantage I think it's in the time complexity domain, since we make a single transformation on the entire scene.

A possible approach might be to recursively assemble an overall, comprehensive purpose of the scebe, combining recursively, the purpose of entities of lower-hierarchy entitis, and appy the transformation, basing it exclusively on the overall meaning -rather than on individual meanings as in strategy 1.-

Two of the main complexities described above would be removed, such that this entire approach ends up having these problems:
- How to identify entities ?
- How to derive a complete scene since in the *target world* representation there is single entities ?
