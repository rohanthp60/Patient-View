**My role**

Major part, I decided the overall architecture of the system, and limitting the scope. 
1. I decided on the granularity of simulation of kidney.
2. Designed and chose the configuration of the multimodal.
3. Decision on which model to use as different components of the system
4. Making design choices in the deployment, evaluation metrics, dataset generation
5. Interpreting the results


**Where AI assisted**

1. First point of contact to brainstorm the disease choice, and references to major sites and resources to study more on them.
2. A lot of mechanical implementations were offloaded to AI. For example:
    - generation of episodes
    - transforming grid of pixels to ellipse while imaging the kidney
    - displaying the declination trends
    - boilerplate codes for training the model
    - loading pretrained models and setting them up
3. Making changes which required cascading changes in multiple places.


**Some mistakes caught**
1. It copied the rules use with recording the blood markers from the kidney state, into the checking system. More specifically, it refered to that rule to in the prompt to clical-letter generator while making inference from the given blood markers in it's context.
2. For the NLI, it reversed the place for hypothesis and premise.
3. Assuming the data-types in the function parameters, which practically will never be encountered.
4. The BERT model was unfrozen, as a result large overfitting was being observed while training.
5. While recording kidney states, it didn't perform deepcopy of the kidney objects, as a result, all of the kidney snapshots in the episodes array had the same state as the final one.


**Summary**: AI assisted me in transforming ideas into code in a greater pace.
