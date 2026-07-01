# MedGEMMA Feature Naming Prompt

You are reviewing top-activating knee radiograph exemplars for one sparse autoencoder feature from a frozen ConvNeXt KL-grading model.

For the provided image crops or full images, identify the shared radiographic concept that best explains why this SAE feature activates. Focus on clinically meaningful knee OA findings such as osteophytes, joint-space narrowing, subchondral sclerosis, trabecular texture, alignment, positioning, image quality, or soft-tissue shadows.

Return:

1. A concise feature name.
2. A one-sentence visual definition.
3. The likely anatomical compartment or region.
4. Whether the feature appears causal, confounded, or uncertain.
5. Any negative examples or artifacts that should be used to falsify the name.

