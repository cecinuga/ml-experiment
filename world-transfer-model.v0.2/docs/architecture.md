# World Definition
First of all let's define what a *world* is :
A *world* is an homogeneous (under some properties) collection of entities with their specific purpose. 
*e.g A forest, cities or a medieval  village are examples of worlds*

# WTM Definition
A **WTM** (World Transfer Model) is a machine learning model defined as: 
A model able to apply some *transformations* to the input, mantaining some *invariants*, respecting some *requirements*.

In this document we inspect the use of a WTM considering the task of semantic style transfer on images or videos.

Below the set of transformations, invariants and requirements for this use case.
## Transformations
- colors
- shape
- shading (computed from the new shape and the input lighting, never stored)
## Invariants
- position
- size
- purpose preservation (the purpose of the transformated entities *e.g a Car and a horse-drawn carriage has the same semantic purpose: transport of people*)
- lighting
- pose
## Requirements
- coherence between transformation reference (the world they come from)

---
# Representations
A representation is a way to consider a set of properties of a certain entity; It's the output $z_x$ of the encoder, given the input $x$ so 
$$z_x = Enc(x)$$

The WTM should have two differents representation per entity (and two differents encoder):
- Transform Representation
- Invariant Representation

Each described below:

## Transform Representation
in this case, each entity representation carries the property that are subject to transformations, so:
- colors
- shape
$$z_x^t = Enc_T(x)$$
The $Enc_T$ produce an absolute representation of the object, it doesn't depende on others objects.
For this reason shading is not here: it depends on the lighting of the scene, so it's computed by the WTM.

The $Enc_T$ is applied only to the entities of the *reference world*. The colors and shape of the input entities never enter the WTM, so the model can't just copy the input.

## Invariant Representation
In this case the representation carry the information about the input $x$ that we don't want modify, these information are: 
- position
- size
- purpose (the purpose of the transformated entities *e.g a Car and a horse-drawn carriage has the same semantic purpose: transport of people*)
- lighting
- pose

The $Enc_I$ produce a relative -to the scene- representation of the object, it strictly depends on the scene. This is true for both the input entities and the *reference world* entities.

$$z_x^i = Enc_I(x | scene)$$

## What Purpose Is ?
I think that the most challenging question about this architecture, -and in life- is how to define the purpose of an entity ?

I think, that the purpose is not an absolute property of a certain objects, instead purpose is measured in relation to the environment that surrounds us.

A car is the same purpose of a horse-drawn carraige: both need to transport people -or stuffs-
There is no car without people.

Another possible definition of purpose -and I think they are equal- is to define something answering the following question: *What are you for, here ?* 
The *here* is important: *Why you exist ?* is a different question, because the answer doesn't depend on the scene. *e.g A car in a museum exists to transport people, but in that scene it's there to be looked at*

### Purpose Selection
Entity purpose is strictly correlated to other entities in the scene.

**Why corrects parts don't imply a correcy whole ?**
**Counterexample**. The input is a gas station, with a car next to a fuel pump. The target world is a medieval village, and you match each entity on its own purpose:

| Input     | Purpose                                       | Match               | Correct alone? |
| --------- | --------------------------------------------- | ------------------- | -------------- |
| Car       | transports people by road                     | hand-carried litter | yes            |
| Fuel pump | restores the energy of the vehicle next to it | hay trough          | yes            |

Every match is right, and position and size are preserved, but the scene is broken. The original meant "a vehicle is being refueled", and a litter doesn't eat hay. The right match was a horse-drawn carriage, but you only see that _after_ knowing the fuel pump became a hay trough.

**Why it happens.** The purpose of a scene depends on its entities _and_ their relations:

$$P(scene) = F(p_1,...,p_n, relations)$$
Matching one entity at a time checks each $p_i$ and never the relations. In statistical terms, correct marginals don't determine the joint distribution.

The scene context of $Enc_I$ is not enough to solve this: it sees the relations between the *input* entities, not between the chosen ones. For this reason the matches should be chosen together, with a *joint selection* (see *How to map entities*).

---
# Architecture
A WTM should have only the capacity to apply the *transformation* properties; To accomplish the goal of respecting *invariants*, they should be guaranteed by the architecture where possible; the remaining ones should be encoded as losses, so by doing the training, the model should become better at respecting them. -this can be viewed as a regularized approach-.

| Invariant | Mechanism                                                               | Loss |
| --------- | ----------------------------------------------------------------------- | ---- |
| position  | copied from the input to the recomposition, the WTM never outputs it    | no   |
| size      | the transformed entity is rescaled to the input size                    | no   |
| purpose   | the entity is retrieved by purpose, it's as good as $Enc_I$             | no   |
| lighting  | given to the WTM as a condition, but the model could ignore it          | yes  |
| pose      | given to the WTM as a condition, but the model could ignore it          | yes  |

The invariants say nothing about colors and shape, so another loss is needed to learn them: the *self-reconstruction*. An entity $x$ of the *reference world* is split in its two representations, and the model should rebuild it:
$$\hat{x} = Dec(WTM(z_x^t, z_x^i))$$
$$L = L_{rec}(x, \hat{x}) + \lambda_l L_{lighting} + \lambda_p L_{pose}$$
The target is the entity itself, so there is no need of labels. At inference time, $z^t$ comes from the *reference world* entity and $z^i$ from the input entity.

Requirements should be respected implicitly by the design of the architecture.

## World Representation
There is some big problem of this model:
1. How to choose a specific *world* reference ?
2. How to represent a *world* ? 
3. Where the *world* representation should be stored ?  
4. How to map entities between *input world* and *reference world* ?

### 1. How to choose a specific *world* reference ?
A *world representation* should be choose through a *world reference prompt* like a text prompt, or any other kind of types; the process should be multi-modal.

Embedding the prompt and applying something like cosine similarity, we should be able to choose the best fit *world representation*

### 2. How to represent a *world* ? 
The *world* should be represented as a complete latent space of embeddings of some crucial entities of that world.
The representation of each entity should carries these informations:
- colors
- shape
- purpose

The *world* should also carry which entities appear together, because the *joint selection* needs it.

### 3. Where the *world* representation should be stored ?  
The *world* representation shouldn't be represented inside the weights of the WTM.
Since we want that the model remain relatively small -number of trainable parameters-  we need to store and retrieve the *world representation* outsite, like from a vector database (or another model), is not discussed here. 

### 4. How to map entities between *input world* and *reference world* ?
The entities matching should be done through searching the *world reference entity* that best fit the *purpose* of the input entitiy in its scene.
Maybe with a top-k strategy, with **k** runtime configurable.

The top-k gives **k** candidates for each input entity, then the *joint selection* choose one candidate per entity, considering all of them together:
$$\max_{c_1,...,c_n} \sum_i sim(p_i, p_{c_i}) + \beta \sum_{i<j} compat(c_i, c_j)$$
- $c_i$ is the candidate chosen for the input entity $i$
- $sim$ is how much the purpose of the candidate fits the purpose of the input entity
- $compat$ is how much two candidates appear together in the *reference world*
- $\beta$ is how much the relations count with respect to the single matches

## Architecture Graph

```mermaid
flowchart TD
    subgraph OFFLINE["1. Offline: build the world store"]
        REF["Reference world data"] --> EXR["Entity extraction"]
        EXR --> IER["InvariantEncoder"]
        REF -->|"scene context"| IER
        EXR --> TER["TransformEncoder"]
        IER -->|"key: purpose"| DB[("World store")]
        TER -->|"value: colors, shape"| DB
        EXR -->|"entities that appear together"| DB
    end

    subgraph SELECT["2. World selection"]
        PROMPT["World reference prompt"] --> PENC["Prompt encoder"]
        PENC --> WRET["World retrieval"]
        WRET --> ACTIVE[("Active world")]
    end

    subgraph INFER["3. Scene transformation"]
        IN["Input scene"] --> EXI["Entity extraction"]
        EXI --> IEI["InvariantEncoder"]
        IN -->|"scene context"| IEI
        IEI -->|"query: purpose"| MATCH["Purpose matching, top-k"]
        MATCH -->|"k candidates per entity"| JOINT["Joint selection"]
        JOINT -->|"colors, shape"| WTM["World Transfer Model"]
        IEI -->|"lighting, pose"| WTM
        WTM -->|"colors, shape, computed shading"| TREP["Transformed entity representations"]
        TREP --> COMP["Scene recomposition"]
        IEI -->|"position, size"| COMP
        COMP --> TWR["Transformed scene representation"]
        TWR --> DEC["Decoder"]
        DEC --> OUT["Output scene"]
    end

    DB --> WRET
    ACTIVE -->|"keys and values"| MATCH
    ACTIVE -->|"entities that appear together"| JOINT
```
## Transformations
This paragraph has the goal to go in detail of how to apply transformations of colors and shape.

First of all let's say that each transformations should be applied in latent space, for this reason we foresee the use of encoders and decoders.

Below is described the approach to transform an entire scene:

### Divide et Impera
We intend to use a divide et impera approach: to transform an entire scene, we begin by transforming the individual entities, and then recombine everything.

This approach has the advantage of mantain greater consistency and fidelity for each individual entity, but it introduce some complexities:
1. How to identity entities ?  
2. The final reassembly step required to obtain the complete scene.
3. This approach has linear complexity relative to the number of entities to be transformed, except for the *joint selection*: trying all the combinations costs $k^n$, so an approximated search is needed *e.g greedy or beam search*.

Using this aproach should foresee the possibility of configure a threshold for hierarchical entity recognition. *e.g Are a parking lot a single entity or the single cars are ?*

A recursive reasoning is not considered in this proposal due the complexity.

Someone might think that an additional layer of complexity could exist, introduced by the need to ensure coherence across the entire scene; 
But since this is a foundamental *requiremet* it should be satisfied by the architecture design, In this proposal this *requirement* is satisfied by the fact that all the target entities come from the same *world* and are choose together by the *joint selection*, matching the purpose of each object in the input scene and the relations between them. This is not a guarantee, it's as good as the relations stored in the *world representation*. 

### WTM - Purpose
A WTM should be able to capture the purpose of an entity inferring it, without the need of labels or other type of supervised learning.
