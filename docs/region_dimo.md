# Region-DiMO and CBC

CBC distills an SFT Teacher into a one-step Student. The frozen Teacher and the learned Auxiliary supply the forward-KL surrogate direction. The Student samples categorically and locks source tokens outside the generation region. The Auxiliary learns on fresh batches using label-smoothed cross-entropy against samples from the updated Student. Each cycle updates the Student EMA.

Geometry-guided pseudo masks use the 8-connected signed distance on the VQ grid. The normalized spatial weights combine geometric core and boundary terms with conditional/unconditional Teacher JS evidence. In the `without_w` ablation, geometry still guides pseudo-mask selection and JS supplies the loss weights.

See [release configuration](release_configuration.md) for inputs and compatibility. Legacy JSON files remain readable by the trainer. The configuration supplied to an existing run must match the saved trajectory and world size. The training checkpoint stores Student, Auxiliary, EMA, optimization state and rank-local progress. Inference can select the EMA from a complete checkpoint or load its exported weights.
