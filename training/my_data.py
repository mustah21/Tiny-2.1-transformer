# Transformer Q&A dataset for Tiny-2.1
#
# All examples use printable ASCII characters.
# Each training example should fit Tiny-2.1's CTX=128 limit.
#
# Topic coverage:
# - Transformer basics
# - Attention and Q/K/V
# - Multi-head attention
# - Positional information
# - Transformer blocks
# - Encoder/decoder models
# - GPT/BERT/T5
# - Training and loss
# - Tokenization
# - Generation
# - Scaling
# - Fine-tuning
# - LoRA/QLoRA
# - RAG
# - KV cache
# - Quantization
# - MoE
# - Distillation
# - LLM concepts
# - Conceptual questions
# - Common misconceptions

import random


PAIRS = [

    # ============================================================
    # 1. TRANSFORMER BASICS
    # ============================================================

    ("What is a Transformer?",
     "A Transformer is a neural network architecture based mainly on attention."),

    ("What is a Transformer model?",
     "A Transformer model processes sequences using attention and neural network layers."),

    ("Why are Transformers important?",
     "Transformers can model long range relationships and train efficiently in parallel."),

    ("What problem do Transformers solve?",
     "They model relationships between tokens in sequences such as text."),

    ("What is the main idea behind Transformers?",
     "The main idea is to use attention to relate tokens to other tokens."),

    ("What replaced recurrent networks in many NLP tasks?",
     "Transformers replaced recurrent networks in many modern NLP tasks."),

    ("Do Transformers need recurrence?",
     "No. Transformers can process all input positions in parallel during training."),

    ("Do Transformers process tokens one at a time?",
     "Training is parallel, although autoregressive generation produces tokens sequentially."),

    ("What is a token?",
     "A token is a unit of input such as a word, subword, or character."),

    ("What does a Transformer consume?",
     "A Transformer consumes a sequence of token representations."),

    ("What is an LLM?",
     "An LLM is a large language model trained to model sequences of language."),

    ("Are all Transformers language models?",
     "No. Transformers are also used for vision, audio, biology, and other tasks."),

    ("Can Transformers process images?",
     "Yes. Images can be divided into patches and processed as token sequences."),

    ("Can Transformers process audio?",
     "Yes. Audio can be represented as sequences of features or tokens."),

    ("What makes a Transformer different from an RNN?",
     "A Transformer uses attention instead of recurrence as its main sequence mechanism."),

    ("What makes Transformers different from CNNs?",
     "Transformers use attention to model relationships while CNNs use local convolutions."),

    ("What is the Transformer paper?",
     "It is the 2017 paper that introduced the Transformer architecture."),

    ("Who introduced the Transformer?",
     "The Transformer was introduced by Vaswani and colleagues in 2017."),

    ("What is the title of the Transformer paper?",
     "The paper is titled Attention Is All You Need."),

    ("What does attention is all you need mean?",
     "It refers to using attention as the main mechanism for sequence modeling."),


    # ============================================================
    # 2. ATTENTION
    # ============================================================

    ("What is attention?",
     "Attention lets a token assign different importance to other tokens."),

    ("Why is attention useful?",
     "Attention lets the model focus on relevant parts of the input."),

    ("How does attention work?",
     "Attention compares queries with keys and uses the resulting weights on values."),

    ("What does attention calculate?",
     "Attention calculates weighted combinations of value vectors."),

    ("What is an attention score?",
     "An attention score measures how strongly one token relates to another."),

    ("What are attention weights?",
     "Attention weights indicate how much each value contributes to the output."),

    ("What is scaled dot product attention?",
     "It computes softmax(QK transpose divided by sqrt of d) multiplied by V."),

    ("Why scale attention scores?",
     "Scaling prevents large dot products from making softmax overly sharp."),

    ("Why divide attention by sqrt of d?",
     "The scaling keeps dot product magnitudes more stable as dimension increases."),

    ("What is softmax doing in attention?",
     "Softmax converts attention scores into normalized weights."),

    ("Do attention weights sum to one?",
     "Yes. Softmax makes the weights across the attended positions sum to one."),

    ("Can attention focus on multiple tokens?",
     "Yes. Attention can assign different weights to many tokens at once."),

    ("Can a token attend to itself?",
     "Yes. Self attention normally allows a token to attend to itself."),

    ("What is self attention?",
     "Self attention computes relationships between tokens within the same sequence."),

    ("What is cross attention?",
     "Cross attention lets one sequence attend to representations from another sequence."),

    ("What is causal attention?",
     "Causal attention prevents a token from attending to future tokens."),

    ("Why use causal attention?",
     "It prevents a language model from seeing future target tokens during training."),

    ("What is an attention mask?",
     "An attention mask controls which positions are allowed to interact."),

    ("What is a causal mask?",
     "A causal mask blocks attention from each position to later positions."),

    ("Why is causal masking triangular?",
     "Each position can see itself and earlier positions but not later positions."),


    # ============================================================
    # 3. QUERY KEY VALUE
    # ============================================================

    ("What does Q mean in attention?",
     "Q means query and represents what information a token is looking for."),

    ("What does K mean in attention?",
     "K means key and represents information that can be matched by queries."),

    ("What does V mean in attention?",
     "V means value and contains information that attention passes to the output."),

    ("What is a query vector?",
     "A query vector represents what information a token wants from other tokens."),

    ("What is a key vector?",
     "A key vector represents information used to match against queries."),

    ("What is a value vector?",
     "A value vector contains information that is combined using attention weights."),

    ("How are Q K and V created?",
     "They are usually produced by separate learned linear projections of the input."),

    ("Why have separate Q K and V projections?",
     "They let the model learn different representations for matching and information."),

    ("What does Q times K measure?",
     "The dot product measures similarity between a query and a key."),

    ("What happens after QK is calculated?",
     "The scores are scaled, masked when needed, passed through softmax, and applied to V."),

    ("Can Q K and V have different dimensions?",
     "They can in general, but standard self attention often uses matching dimensions."),

    ("Does Q contain the final information?",
     "No. Q helps determine which keys and values should receive attention."),

    ("Does K contain the output information?",
     "No. K helps determine how well another token matches a query."),

    ("Does V determine attention weights?",
     "No. Q and K determine the scores while V provides the information."),

    ("What determines attention weights?",
     "The similarity between queries and keys determines the attention weights."),


    # ============================================================
    # 4. MULTI HEAD ATTENTION
    # ============================================================

    ("What is multi head attention?",
     "Multi head attention runs several attention mechanisms in parallel."),

    ("Why use multiple attention heads?",
     "Different heads can learn different relationships or representation patterns."),

    ("What is an attention head?",
     "An attention head is one independent attention computation inside multi head attention."),

    ("Can attention heads learn different things?",
     "Yes. Different heads may specialize in different relationships or features."),

    ("What happens after multiple heads?",
     "Their outputs are concatenated and projected into the model dimension."),

    ("Why split the embedding across heads?",
     "Splitting allows multiple attention patterns to be learned in parallel."),

    ("What is head dimension?",
     "Head dimension is the feature dimension handled by one attention head."),

    ("How is head dimension calculated?",
     "For equal heads, head dimension is model dimension divided by head count."),

    ("Can the number of heads be larger than the model dimension?",
     "Not when each head requires a positive integer feature dimension."),

    ("Does more heads always improve a Transformer?",
     "No. More heads can help or hurt depending on model size and the task."),

    ("What happens with one attention head?",
     "The model uses one attention pattern instead of several parallel patterns."),

    ("What happens with many attention heads?",
     "The representation is divided among more independent attention patterns."),

    ("Is multi head attention always necessary?",
     "No. A model can use single head attention, although multi head attention is common."),


    # ============================================================
    # 5. POSITIONAL INFORMATION
    # ============================================================

    ("Why does a Transformer need position information?",
     "Attention alone does not inherently tell the model the order of tokens."),

    ("What is positional encoding?",
     "Positional encoding adds information about where tokens occur in a sequence."),

    ("What are positional embeddings?",
     "Positional embeddings are learned or fixed vectors representing token positions."),

    ("Why does word order matter?",
     "Changing word order can change the meaning of a sentence."),

    ("Can self attention understand order without positions?",
     "Standard self attention alone does not distinguish permutations of the input."),

    ("What are sinusoidal positional encodings?",
     "They encode positions using sine and cosine functions at different frequencies."),

    ("Are positional embeddings always learned?",
     "No. Some models use fixed or relative position methods."),

    ("What are relative positions?",
     "Relative positions describe distances or relationships between token positions."),

    ("What is RoPE?",
     "RoPE is Rotary Position Embedding, which encodes position through rotations of vectors."),

    ("Why is RoPE popular?",
     "RoPE provides useful relative position information and works well in language models."),

    ("What is ALiBi?",
     "ALiBi adds position dependent attention biases based on token distance."),

    ("Can a Transformer work without explicit position embeddings?",
     "Some architectures use alternative mechanisms that encode position implicitly."),


    # ============================================================
    # 6. TRANSFORMER BLOCK
    # ============================================================

    ("What is a Transformer block?",
     "A Transformer block usually contains attention, an MLP, normalization, and residual paths."),

    ("What is an MLP in a Transformer?",
     "The MLP is a feed forward network applied independently to each token."),

    ("What is the feed forward layer?",
     "It transforms each token representation using learned nonlinear projections."),

    ("Why use an MLP after attention?",
     "Attention mixes information while the MLP transforms each token's features."),

    ("What is a residual connection?",
     "A residual connection adds a layer's input to its output."),

    ("Why use residual connections?",
     "They improve gradient flow and make deep networks easier to optimize."),

    ("What is normalization in a Transformer?",
     "Normalization stabilizes activations and can make training more reliable."),

    ("What is LayerNorm?",
     "LayerNorm normalizes features within each token representation."),

    ("What is RMSNorm?",
     "RMSNorm scales activations using their root mean square without subtracting the mean."),

    ("Why use RMSNorm?",
     "RMSNorm can provide stable training with a simpler normalization operation."),

    ("What is pre norm?",
     "Pre norm places normalization before the attention and MLP sublayers."),

    ("What is post norm?",
     "Post norm places normalization after a residual sublayer."),

    ("What is a Transformer feed forward network?",
     "It is usually an MLP that expands, activates, and projects token representations."),

    ("Why is the MLP often wider than the model dimension?",
     "A wider hidden layer gives the model more nonlinear representation capacity."),

    ("What is the hidden dimension of an MLP?",
     "It is the width of the intermediate feed forward layer."),

    ("What is GELU?",
     "GELU is a smooth activation function commonly used in Transformer MLPs."),

    ("What is ReLU?",
     "ReLU outputs zero for negative values and the input for positive values."),

    ("Can Transformers use ReLU?",
     "Yes. ReLU is valid, although many modern language models use other activations."),


    # ============================================================
    # 7. ENCODERS AND DECODERS
    # ============================================================

    ("What is a Transformer encoder?",
     "An encoder converts an input sequence into contextual representations."),

    ("What is a Transformer decoder?",
     "A decoder generates or transforms output sequences using masked attention."),

    ("What is an encoder only model?",
     "It uses Transformer encoder blocks and is often suited to understanding tasks."),

    ("What is a decoder only model?",
     "It uses causal Transformer blocks and is commonly used for text generation."),

    ("What is an encoder decoder model?",
     "It has an encoder for input context and a decoder for generating output."),

    ("What is BERT?",
     "BERT is an encoder only Transformer model designed mainly for language understanding."),

    ("What is GPT?",
     "GPT is a family of decoder only autoregressive Transformer language models."),

    ("What is T5?",
     "T5 is an encoder decoder Transformer that treats many tasks as text to text."),

    ("What is an autoregressive model?",
     "An autoregressive model predicts the next token using previous tokens."),

    ("Why is GPT decoder only?",
     "GPT generates text autoregressively using causal self attention."),

    ("Why is BERT encoder only?",
     "BERT was designed to build bidirectional contextual representations for understanding."),

    ("Can BERT generate text normally?",
     "BERT is not designed for standard left to right autoregressive generation."),

    ("Can GPT see future tokens during training?",
     "No. Causal masking prevents GPT from using future target tokens."),


    # ============================================================
    # 8. TOKENIZATION
    # ============================================================

    ("What is tokenization?",
     "Tokenization converts raw text into discrete tokens that a model can process."),

    ("Why tokenize text?",
     "Neural networks need numerical representations instead of raw text strings."),

    ("What is a tokenizer?",
     "A tokenizer converts text into tokens and usually maps them to token IDs."),

    ("What is a token ID?",
     "A token ID is an integer representing a token in the vocabulary."),

    ("What is a vocabulary?",
     "A vocabulary is the set of tokens known by a tokenizer."),

    ("What is subword tokenization?",
     "Subword tokenization splits text into reusable pieces smaller than whole words."),

    ("What is BPE?",
     "BPE is Byte Pair Encoding, a common algorithm for building subword vocabularies."),

    ("What is WordPiece?",
     "WordPiece is a subword tokenization method used by models such as BERT."),

    ("What is SentencePiece?",
     "SentencePiece is a tokenizer framework that can learn subword vocabularies directly."),

    ("Why not use one token per word?",
     "Word vocabularies become huge and struggle with rare or unseen words."),

    ("Why not use one token per character?",
     "Character sequences are long and require more computation for the same text."),

    ("What is an unknown token?",
     "An unknown token represents input that the tokenizer cannot represent directly."),

    ("What is a special token?",
     "A special token has a structural role such as beginning, ending, or padding."),

    ("What is padding?",
     "Padding adds extra tokens so sequences in a batch can share a common length."),

    ("What is a padding mask?",
     "A padding mask prevents meaningless padding tokens from affecting computation."),

    ("What is context length?",
     "Context length is the maximum sequence length a model can process at once."),


    # ============================================================
    # 9. EMBEDDINGS AND LOGITS
    # ============================================================

    ("What is an embedding?",
     "An embedding maps a discrete token ID to a continuous vector."),

    ("What is a token embedding?",
     "A token embedding is a learned vector representing a token."),

    ("What is an embedding matrix?",
     "An embedding matrix stores a vector for every token in the vocabulary."),

    ("What is the model dimension?",
     "The model dimension is the width of the main Transformer representations."),

    ("What are logits?",
     "Logits are unnormalized scores produced before converting them into probabilities."),

    ("What does the output projection do?",
     "It maps the final hidden representation to scores over the vocabulary."),

    ("What is weight tying?",
     "Weight tying reuses the input embedding matrix for the output vocabulary projection."),

    ("Why tie input and output embeddings?",
     "Weight tying reduces parameters and can improve language modeling efficiency."),

    ("What is a vocabulary logit?",
     "It is the score assigned to one vocabulary token before softmax."),

    ("What is the output probability?",
     "It is the normalized probability assigned to a possible next token."),


    # ============================================================
    # 10. TRAINING
    # ============================================================

    ("How is a language Transformer trained?",
     "It is commonly trained by predicting target tokens from previous context."),

    ("What is next token prediction?",
     "The model predicts the token that should come after the current context."),

    ("What is language modeling loss?",
     "It measures how well predicted token probabilities match the target tokens."),

    ("What is cross entropy?",
     "Cross entropy measures the difference between target distributions and predicted probabilities."),

    ("Why use cross entropy for language modeling?",
     "It directly trains the model to assign high probability to the correct next token."),

    ("What is teacher forcing?",
     "Teacher forcing feeds the correct previous tokens while training an autoregressive model."),

    ("What is an epoch?",
     "An epoch is one complete pass through a training dataset."),

    ("What is a training step?",
     "A training step usually processes one batch and updates model parameters."),

    ("What is batch size?",
     "Batch size is the number of training examples processed in one step."),

    ("What is learning rate?",
     "Learning rate controls how large parameter updates are during optimization."),

    ("What happens if learning rate is too high?",
     "Training can become unstable or fail to converge."),

    ("What happens if learning rate is too low?",
     "Training can become unnecessarily slow."),

    ("What is Adam?",
     "Adam is an optimizer that adapts parameter updates using gradient statistics."),

    ("What is AdamW?",
     "AdamW is Adam with decoupled weight decay."),

    ("What is weight decay?",
     "Weight decay discourages excessively large model weights and can regularize training."),

    ("What is gradient clipping?",
     "Gradient clipping limits gradient magnitude to reduce unstable parameter updates."),

    ("What are exploding gradients?",
     "Exploding gradients occur when gradients become excessively large during training."),

    ("What are vanishing gradients?",
     "Vanishing gradients become extremely small and make learning difficult."),

    ("What is overfitting?",
     "Overfitting occurs when a model fits training data but performs poorly on unseen data."),

    ("What is underfitting?",
     "Underfitting occurs when a model cannot adequately learn the training patterns."),

    ("How can overfitting be detected?",
     "Training performance improves while validation performance stops improving or worsens."),

    ("Why use a validation set?",
     "A validation set helps evaluate generalization during development."),

    ("Why use a test set?",
     "A test set provides a final estimate on data not used for model decisions."),


    # ============================================================
    # 11. PARAMETERS AND SCALING
    # ============================================================

    ("What is a model parameter?",
     "A parameter is a learned numerical value in a neural network."),

    ("What does parameter count mean?",
     "Parameter count is the number of learned numerical values in a model."),

    ("Why do larger models usually need more compute?",
     "More parameters generally require more memory and computation."),

    ("Does more parameters always mean better performance?",
     "No. Data quality, architecture, training, and compute also matter."),

    ("What is model width?",
     "Model width is the size of the hidden representation, often called D."),

    ("What is model depth?",
     "Model depth is the number of Transformer blocks or layers."),

    ("What happens when depth increases?",
     "More layers can increase capacity but also increase computation and optimization difficulty."),

    ("What happens when width increases?",
     "Wider representations can increase capacity and parameter count."),

    ("What happens when MLP width increases?",
     "The feed forward network gains more parameters and nonlinear capacity."),

    ("Why scale both width and depth?",
     "Different dimensions provide different ways to increase model capacity."),

    ("What is a scaling law?",
     "A scaling law describes how performance changes with factors such as model size and data."),

    ("Does scaling always improve a model?",
     "Scaling usually helps when compute, data, and training are sufficient."),

    ("What is compute efficient training?",
     "It aims to achieve a target capability using as little computation as practical."),

    ("What is parameter efficiency?",
     "Parameter efficiency measures capability achieved relative to the number of parameters."),


    # ============================================================
    # 12. GENERATION AND INFERENCE
    # ============================================================

    ("What is inference?",
     "Inference is using a trained model to produce predictions."),

    ("What is autoregressive generation?",
     "The model predicts one token, adds it to the context, and predicts the next token."),

    ("Why is generation sequential?",
     "Each new token depends on tokens generated earlier."),

    ("What is greedy decoding?",
     "Greedy decoding always chooses the token with the highest current probability."),

    ("What is sampling?",
     "Sampling randomly selects tokens according to their predicted probability distribution."),

    ("What is temperature?",
     "Temperature changes the sharpness of the probability distribution during sampling."),

    ("What happens when temperature increases?",
     "Higher temperature usually makes sampling more random."),

    ("What happens when temperature decreases?",
     "Lower temperature makes sampling more focused on high probability tokens."),

    ("What is top k sampling?",
     "Top k sampling restricts random selection to the k highest probability tokens."),

    ("What is top p sampling?",
     "Top p sampling selects from the smallest set of tokens whose probabilities reach p."),

    ("What is beam search?",
     "Beam search keeps several high scoring candidate sequences during generation."),

    ("Is greedy decoding always best?",
     "No. The best decoding method depends on the task and desired behavior."),

    ("What is hallucination in an LLM?",
     "Hallucination is generated information that is unsupported, false, or fabricated."),

    ("Why do LLMs hallucinate?",
     "They optimize token prediction rather than directly verifying whether claims are true."),

    ("Can lower temperature eliminate hallucinations?",
     "No. Lower temperature can change outputs but does not guarantee factual accuracy."),


    # ============================================================
    # 13. KV CACHE
    # ============================================================

    ("What is a KV cache?",
     "A KV cache stores previous attention keys and values during autoregressive generation."),

    ("Why use a KV cache?",
     "It avoids recomputing previous keys and values for every generated token."),

    ("Does KV caching speed up generation?",
     "Yes. It can greatly reduce repeated attention computation during decoding."),

    ("What does KV mean in KV cache?",
     "KV refers to the key and value tensors from attention."),

    ("Does KV cache store queries?",
     "Usually no. It primarily stores keys and values from previous tokens."),

    ("What is the cost of a KV cache?",
     "It consumes memory that grows with context length, layers, and hidden dimensions."),

    ("Why can long context require lots of memory?",
     "Attention activations and cached keys and values grow with sequence length."),


    # ============================================================
    # 14. FINE TUNING
    # ============================================================

    ("What is fine tuning?",
     "Fine tuning continues training a pretrained model on a narrower dataset or task."),

    ("Why fine tune a language model?",
     "Fine tuning adapts a pretrained model to specific behaviors, domains, or tasks."),

    ("What is supervised fine tuning?",
     "It trains a model using labeled input and desired output examples."),

    ("What is instruction tuning?",
     "Instruction tuning trains a model to follow natural language instructions."),

    ("What is domain adaptation?",
     "Domain adaptation adjusts a model to data from a particular domain."),

    ("What is catastrophic forgetting?",
     "It is the loss of previously learned abilities during training on new data."),

    ("What is parameter efficient fine tuning?",
     "PEFT adapts a model while updating only a small portion of its parameters."),

    ("What is LoRA?",
     "LoRA adapts a model using small trainable low rank matrices instead of full weight updates."),

    ("Why is LoRA efficient?",
     "LoRA trains far fewer parameters and usually requires less memory than full fine tuning."),

    ("What is QLoRA?",
     "QLoRA combines quantized base weights with LoRA adapters for memory efficient fine tuning."),

    ("Does LoRA change the original model weights?",
     "Standard LoRA keeps the base weights frozen and learns separate adapter weights."),

    ("What is an adapter?",
     "An adapter is a small trainable component added to a pretrained model."),

    ("What is full fine tuning?",
     "Full fine tuning updates all or nearly all model parameters."),


    # ============================================================
    # 15. RAG
    # ============================================================

    ("What is RAG?",
     "RAG means Retrieval Augmented Generation and combines retrieval with generation."),

    ("Why use RAG?",
     "RAG gives a model external information that may not be stored in its parameters."),

    ("How does RAG work?",
     "A retriever finds relevant information and a language model uses it to generate an answer."),

    ("What is retrieval?",
     "Retrieval finds relevant documents or chunks from an external collection."),

    ("What is a vector database?",
     "A vector database stores embeddings and supports similarity based retrieval."),

    ("What is an embedding model in RAG?",
     "It converts text into vectors used to compare semantic similarity."),

    ("What is a document chunk?",
     "A chunk is a smaller piece of a document used as a retrieval unit."),

    ("Why chunk documents?",
     "Smaller chunks can make retrieval more focused and fit within model context limits."),

    ("Does RAG retrain the language model?",
     "No. Basic RAG retrieves external information at inference time."),

    ("Can RAG reduce hallucination?",
     "RAG can reduce hallucination when relevant and trustworthy information is retrieved."),

    ("Can RAG guarantee factual answers?",
     "No. Retrieval quality and model behavior can still produce incorrect answers."),

    ("What is retrieval augmented generation useful for?",
     "It is useful when answers depend on external, changing, or private information."),


    # ============================================================
    # 16. QUANTIZATION
    # ============================================================

    ("What is quantization?",
     "Quantization represents model values using lower precision numerical formats."),

    ("Why quantize a model?",
     "Quantization can reduce memory use and sometimes improve inference speed."),

    ("What is 8 bit quantization?",
     "It represents weights or activations using 8 bit numerical values instead of higher precision."),

    ("What is 4 bit quantization?",
     "It represents values using approximately four bits of storage per value."),

    ("Does quantization reduce model size?",
     "Yes. Lower precision representations can substantially reduce storage requirements."),

    ("Does quantization always reduce quality?",
     "No. Good quantization methods can preserve much of the original model quality."),

    ("What is post training quantization?",
     "It quantizes an already trained model without retraining the full model."),

    ("What is quantization aware training?",
     "It trains while simulating quantization effects so the model can adapt to lower precision."),

    ("Why is quantization useful for local LLMs?",
     "It allows large models to fit into smaller amounts of RAM or VRAM."),


    # ============================================================
    # 17. KNOWLEDGE AND MEMORY
    # ============================================================

    ("Where is knowledge stored in an LLM?",
     "Much learned statistical information is encoded in the model parameters."),

    ("Are Transformer parameters a database?",
     "No. Parameters encode distributed statistical patterns rather than explicit database rows."),

    ("Can an LLM access the internet by itself?",
     "Not unless it is connected to a tool or system that provides internet access."),

    ("Does a model remember every training example exactly?",
     "No. Models generally learn statistical patterns, although memorization can occur."),

    ("What is in context learning?",
     "It is adapting behavior from examples included directly in the current prompt."),

    ("Does in context learning update model weights?",
     "No. Normal in context learning changes the prompt, not the parameters."),

    ("What is few shot learning?",
     "Few shot learning gives a model a small number of examples in the prompt."),

    ("What is zero shot learning?",
     "Zero shot learning asks the model to perform a task without example demonstrations."),

    ("What is a system prompt?",
     "A system prompt provides high level instructions or behavior guidance to a model."),

    ("What is context?",
     "Context is the information available to the model for its current computation."),


    # ============================================================
    # 18. MODERN LLM CONCEPTS
    # ============================================================

    ("What is an AI agent?",
     "An AI agent is a system that uses a model to plan or act toward a goal."),

    ("What is tool calling?",
     "Tool calling lets a model request external functions such as search or database queries."),

    ("Why do agents use tools?",
     "Tools give models capabilities that are not available from text generation alone."),

    ("What is function calling?",
     "Function calling lets a model produce structured requests for predefined functions."),

    ("What is structured output?",
     "Structured output constrains a model response to a specified format such as JSON."),

    ("What is multimodal AI?",
     "Multimodal AI can process or generate multiple data types such as text, images, or audio."),

    ("What is a vision language model?",
     "A vision language model combines visual inputs with language understanding or generation."),

    ("What is an embedding model?",
     "An embedding model maps data such as text into vectors representing useful relationships."),

    ("What is semantic search?",
     "Semantic search retrieves information based on meaning rather than exact keyword matches."),

    ("What is model distillation?",
     "Distillation trains a smaller student model to reproduce useful behavior from a larger teacher."),

    ("Why use knowledge distillation?",
     "It can produce smaller and faster models while retaining useful capabilities."),

    ("What is a teacher model?",
     "A teacher model provides targets or behavior that a student model learns to imitate."),

    ("What is a student model?",
     "A student model is trained to approximate useful behavior from a teacher model."),


    # ============================================================
    # 19. MIXTURE OF EXPERTS
    # ============================================================

    ("What is Mixture of Experts?",
     "Mixture of Experts uses multiple expert networks and routes each token to selected experts."),

    ("What is an MoE model?",
     "An MoE model contains multiple expert networks controlled by a routing mechanism."),

    ("Why use MoE?",
     "MoE can increase total parameter capacity without activating every parameter for each token."),

    ("What is an MoE router?",
     "The router decides which experts should process each token."),

    ("Are all MoE parameters active for every token?",
     "Usually no. Sparse MoE models activate only selected experts per token."),

    ("What is sparse MoE?",
     "Sparse MoE activates only a subset of experts for each input token."),

    ("Can MoE reduce computation?",
     "It can provide large parameter capacity while keeping active computation relatively smaller."),

    ("What is an expert in MoE?",
     "An expert is a neural subnetwork specialized for processing selected tokens."),


    # ============================================================
    # 20. CONCEPTUAL QUESTIONS
    # ============================================================

    ("Why can attention model long range relationships?",
     "A token can directly attend to distant tokens instead of passing information step by step."),

    ("Why is attention expensive for long sequences?",
     "Standard self attention compares many pairs of tokens, giving quadratic sequence cost."),

    ("What does quadratic attention mean?",
     "Attention work grows roughly with the square of sequence length."),

    ("Why is long context difficult?",
     "Long context increases computation and memory requirements for attention and caching."),

    ("Can attention solve every sequence problem?",
     "No. Attention is powerful but has computational and architectural limitations."),

    ("Why does parallel training help Transformers?",
     "Many token positions can be processed simultaneously on GPUs."),

    ("Why is autoregressive inference not fully parallel?",
     "Each generated token depends on the tokens generated before it."),

    ("Why does a Transformer need nonlinear layers?",
     "Nonlinear layers increase the model's ability to represent complex functions."),

    ("Why does attention alone need an MLP?",
     "Attention mixes information while the MLP performs nonlinear feature transformations."),

    ("Why do residual connections help deep Transformers?",
     "They provide shorter paths for information and gradients through many layers."),

    ("Why can more layers hurt a small dataset?",
     "A larger model may overfit or require more optimization steps to learn effectively."),

    ("Why can a smaller model train faster?",
     "Smaller models require fewer computations per training step."),

    ("Why does batch size affect training?",
     "Batch size changes memory use, computation efficiency, and gradient statistics."),

    ("Why does GPU training help Transformers?",
     "GPUs efficiently perform the large parallel matrix operations used by Transformers."),

    ("Why can a GPU still be underused?",
     "Data generation, small batches, transfers, or inefficient code can limit GPU utilization."),

    ("Why can Python become a GPU bottleneck?",
     "Slow CPU side data preparation can leave the GPU waiting for the next batch."),

    ("Why does sequence length affect speed?",
     "Longer sequences increase attention computation and memory use."),

    ("Why does vocabulary size matter?",
     "A larger vocabulary increases embedding and output projection parameters and computation."),

    ("Why can output projection be expensive?",
     "The model may compute logits for every token in a large vocabulary."),

    ("Why is weight tying useful for small models?",
     "It reduces parameter count and reuses a useful learned token representation."),


    # ============================================================
    # 21. COMMON MISCONCEPTIONS
    # ============================================================

    ("Is attention the same as understanding?",
     "No. Attention is a computational mechanism and does not guarantee understanding."),

    ("Does a high attention weight prove importance?",
     "Not necessarily. Attention weights alone do not fully explain model reasoning."),

    ("Do Transformers reason like humans?",
     "Not necessarily. They learn statistical computation that can produce reasoning-like behavior."),

    ("Does a larger model always know more facts?",
     "Not always. Knowledge also depends on training data and training quality."),

    ("Does a low training loss prove generalization?",
     "No. A model can achieve low training loss while overfitting."),

    ("Does more data always improve a model?",
     "More useful and diverse data can help, but poor data may add little value."),

    ("Does more context always improve answers?",
     "No. Extra irrelevant context can increase cost and sometimes reduce answer quality."),

    ("Does RAG mean the model learned the documents?",
     "No. RAG normally retrieves documents without changing model weights."),

    ("Does fine tuning add knowledge perfectly?",
     "No. Fine tuning can add useful behavior but may also cause forgetting or errors."),

    ("Does temperature change model knowledge?",
     "No. Temperature changes sampling behavior rather than the stored model parameters."),

    ("Does token count equal word count?",
     "No. A token can be a word, part of a word, punctuation, or another text unit."),

    ("Does one token always represent one word?",
     "No. Modern tokenizers commonly use subwords."),

    ("Are Transformer layers independent?",
     "No. Each layer receives and transforms representations produced by earlier layers."),

    ("Is attention always bidirectional?",
     "No. Causal attention restricts access to future positions."),


    # ============================================================
    # 22. DEEPER ATTENTION QUESTIONS
    # ============================================================

    ("What happens if attention scores are all equal?",
     "Softmax gives approximately equal attention weights to the available positions."),

    ("What happens if one attention score is much larger?",
     "Softmax gives that position a much larger attention weight."),

    ("Why can softmax saturate?",
     "Very large score differences can make probabilities close to zero and one."),

    ("What does attention output represent?",
     "It is a weighted mixture of value representations based on attention scores."),

    ("Can attention copy information?",
     "Yes. A strong attention weight can allow information from another token to be passed forward."),

    ("Can attention combine information?",
     "Yes. The output is a weighted combination of multiple value vectors."),

    ("Can multiple layers perform more complex attention patterns?",
     "Yes. Later layers can operate on representations already transformed by earlier layers."),

    ("Why stack Transformer blocks?",
     "Stacking blocks allows increasingly complex representations and computations."),

    ("What does depth provide?",
     "Depth provides more sequential transformations of the token representations."),

    ("What does width provide?",
     "Width provides more features that can be represented at each layer."),


    # ============================================================
    # 23. EFFICIENCY
    # ============================================================

    ("What is tokens per second?",
     "It measures how many tokens a system processes or generates per second."),

    ("What is throughput?",
     "Throughput measures how much work a system completes per unit of time."),

    ("What is latency?",
     "Latency is the time required to produce a response or complete an operation."),

    ("Why are training and inference different?",
     "Training computes gradients and updates weights while inference normally does not."),

    ("Why is inference often cheaper than training?",
     "Inference does not normally store backward activations or calculate parameter gradients."),

    ("What is mixed precision?",
     "Mixed precision uses multiple numerical precisions to improve efficiency."),

    ("Why use float16 or bfloat16?",
     "Lower precision can reduce memory use and improve GPU throughput."),

    ("What is bfloat16?",
     "bfloat16 is a reduced precision format designed to retain a wide exponent range."),

    ("What is float32?",
     "float32 is a 32 bit floating point numerical format commonly used for training."),

    ("Why does numerical precision matter?",
     "Precision affects memory use, speed, stability, and the accuracy of numerical computation."),


    # ============================================================
    # 24. MODERN / HOT TOPICS
    # ============================================================

    ("What is a reasoning model?",
     "A reasoning model is trained or designed to perform more deliberate multi step problem solving."),

    ("What is test time compute?",
     "Test time compute is additional computation used during inference to improve an answer."),

    ("What is chain of thought?",
     "Chain of thought refers to intermediate reasoning steps used to solve a problem."),

    ("Does chain of thought always improve accuracy?",
     "No. Its benefit depends on the task, model, prompting, and training."),

    ("What is speculative decoding?",
     "Speculative decoding uses a smaller model to propose tokens that a larger model verifies."),

    ("Why use speculative decoding?",
     "It can accelerate generation while preserving the larger model's output distribution."),

    ("What is model routing?",
     "Model routing selects a model or expert based on the input or task."),

    ("What is test time scaling?",
     "Test time scaling increases inference computation to improve performance on difficult tasks."),

    ("What is long context?",
     "Long context allows a model to process a large number of tokens in one context window."),

    ("Does long context mean perfect memory?",
     "No. A large context window does not guarantee reliable retrieval of every detail."),

    ("What is context compression?",
     "Context compression reduces or summarizes information before providing it to a model."),

    ("What is prompt caching?",
     "Prompt caching reuses computation for repeated prompt content to reduce latency or cost."),

    ("What is synthetic data?",
     "Synthetic data is generated data used for training, evaluation, or augmentation."),

    ("Why use synthetic training data?",
     "It can provide large amounts of targeted examples when high quality human data is limited."),

    ("What is data contamination?",
     "Data contamination occurs when evaluation information appears in model training data."),

    ("Why is data contamination a problem?",
     "It can make evaluation results look better than the model's true generalization ability."),


    # ============================================================
    # 25. MODEL EVALUATION
    # ============================================================

    ("How can a language model be evaluated?",
     "It can be evaluated with held out data, benchmarks, human evaluation, and task specific tests."),

    ("What is perplexity?",
     "Perplexity measures how well a language model predicts a sequence of tokens."),

    ("What does lower perplexity mean?",
     "Lower perplexity generally means the model assigns higher probability to the observed tokens."),

    ("Does lower perplexity guarantee better answers?",
     "No. Perplexity does not capture every aspect of usefulness or factual accuracy."),

    ("What is a benchmark?",
     "A benchmark is a standardized evaluation used to compare model performance."),

    ("Why use held out questions?",
     "Held out questions test whether the model generalizes beyond its training examples."),

    ("Why test paraphrases?",
     "Paraphrases help determine whether a model learned the concept or memorized wording."),

    ("What is memorization?",
     "Memorization is reproducing information or patterns seen during training."),

    ("What is generalization?",
     "Generalization is performing well on examples that were not directly seen during training."),

    ("Why test out of distribution questions?",
     "They show how the model behaves when inputs differ from its training distribution."),


    # ============================================================
    # 26. TRANSFORMER COMPARISONS
    # ============================================================

    ("Transformer vs RNN: which trains more in parallel?",
     "Transformers generally allow much more parallel computation across sequence positions."),

    ("Transformer vs CNN: which has global attention?",
     "Self attention can directly connect distant positions while CNNs use local receptive fields."),

    ("GPT vs BERT: what is the main difference?",
     "GPT is decoder only and autoregressive, while BERT is encoder only and bidirectional."),

    ("BERT vs GPT: which is naturally generative?",
     "GPT is naturally designed for autoregressive generation."),

    ("Encoder vs decoder: which uses causal masking?",
     "Decoder self attention normally uses causal masking for autoregressive generation."),

    ("Fine tuning vs RAG: what is different?",
     "Fine tuning changes model parameters while RAG supplies external context at inference time."),

    ("LoRA vs full fine tuning: what differs?",
     "LoRA updates a small adapter while full fine tuning updates the model weights."),

    ("Quantization vs pruning: what differs?",
     "Quantization reduces numerical precision while pruning removes or zeros parameters."),

    ("RAG vs fine tuning: when is RAG useful?",
     "RAG is useful when information changes frequently or comes from an external knowledge source."),


    # ============================================================
    # 27. PRACTICAL QUESTIONS
    # ============================================================

    ("How do I make a Transformer smaller?",
     "Reduce depth, width, vocabulary size, or other parameter producing components."),

    ("How do I make Transformer training faster?",
     "Use efficient hardware, batching, mixed precision, optimized kernels, and suitable model sizes."),

    ("How can I reduce inference memory?",
     "Quantization, smaller models, shorter context, and efficient caching can reduce memory use."),

    ("How can I improve a small Transformer?",
     "Improve data quality, training duration, architecture, optimization, and evaluation."),

    ("Why might a tiny Transformer memorize my dataset?",
     "A small dataset can be easy to memorize even with a relatively small model."),

    ("How can I test memorization?",
     "Compare exact training questions with unseen paraphrases and unrelated questions."),

    ("How can I test generalization?",
     "Use held out questions that express known concepts using new wording."),

    ("Why should training and test questions differ?",
     "Otherwise evaluation can measure memorization rather than generalization."),

    ("Why should a dataset contain varied questions?",
     "Variation reduces dependence on one exact wording pattern."),

    ("Why should Q&A answers be short for Tiny-2.1?",
     "The model has a context limit of 128 characters and uses character level tokens."),


    # ============================================================
    # 28. MORE CONCEPTUAL QUESTIONS
    # ============================================================

    ("Is attention a lookup table?",
     "No. Attention dynamically computes weighted combinations of representations."),

    ("Is an embedding a definition?",
     "No. An embedding is a learned numerical representation."),

    ("Are logits probabilities?",
     "No. Logits are scores that are usually converted into probabilities with softmax."),

    ("Is softmax part of the Transformer?",
     "Softmax is commonly used in attention and output probability computation."),

    ("Is the Transformer deterministic?",
     "The model computation can be deterministic, but sampling can introduce randomness."),

    ("Why can two runs produce different generations?",
     "Random sampling, initialization, or other stochastic processes can change outputs."),

    ("Why does initialization matter?",
     "Initial weights affect the optimization path during training."),

    ("What is an optimization landscape?",
     "It describes how the training objective varies across possible parameter values."),

    ("Why can training get stuck?",
     "Optimization can struggle with poor learning rates, data, architecture, or numerical issues."),

    ("Why does data diversity matter?",
     "Diverse data exposes the model to more patterns and reduces narrow memorization."),


    # ============================================================
    # 29. ARCHITECTURE EXPERIMENT QUESTIONS
    # ============================================================

    ("What happens if Transformer depth increases?",
     "The model gains more sequential transformations but requires more computation."),

    ("What happens if Transformer width increases?",
     "The model gains larger representations and usually many more parameters."),

    ("What happens if the MLP becomes wider?",
     "The feed forward component gains capacity and increases parameter count."),

    ("What happens if attention heads increase?",
     "The model gets more attention patterns but each head may have a smaller dimension."),

    ("Why compare one versus eight attention heads?",
     "It tests whether splitting attention into more patterns improves learning."),

    ("Why keep other variables fixed in an experiment?",
     "Controlled experiments make it easier to attribute changes to the variable being tested."),

    ("What is a controlled experiment?",
     "It changes one main variable while keeping relevant conditions constant."),

    ("Why compare model size and speed?",
     "A larger model may improve accuracy while reducing training or inference speed."),

    ("What is a model size tradeoff?",
     "It is the balance between capability, memory use, computation, and speed."),

    ("Can the smallest model be the best model?",
     "Yes. A smaller model can offer the best speed and accuracy tradeoff for a task."),


    # ============================================================
    # 30. TINY TRANSFORMERS
    # ============================================================

    ("What is a tiny Transformer?",
     "A tiny Transformer is a small Transformer designed to use limited compute and memory."),

    ("Why study tiny Transformers?",
     "They make architecture and training behavior easier to inspect experimentally."),

    ("Can a tiny Transformer learn useful patterns?",
     "Yes. It can learn useful patterns when the task and dataset fit its capacity."),

    ("Can a tiny Transformer understand language like a large LLM?",
     "Usually not. Its limited capacity and training data restrict its capabilities."),

    ("Why use character level tokens?",
     "Character tokens create a very small vocabulary and make tokenization simple."),

    ("What is the disadvantage of character level tokenization?",
     "Sequences become longer because each character can require a separate token."),

    ("Why is a tiny model useful for education?",
     "Its small size makes training, inspection, and architecture experiments practical."),

    ("What can a tiny model demonstrate?",
     "It can demonstrate attention, training, memorization, generalization, and scaling effects."),

    ("Why compare CPU and GPU training?",
     "The comparison shows how hardware and implementation affect Transformer training speed."),

    ("Why port PyTorch code to Keras?",
     "Porting exposes differences in frameworks while testing whether the same architecture can be reproduced."),

]


def sample(rng):
    q, a = rng.choice(PAIRS)
    return q, a, "transformer"


# ------------------------------------------------------------
# Optional validation
# ------------------------------------------------------------

def validate():
    """Check that every example fits Tiny-2.1's ASCII and context limits."""
    allowed = set(chr(i) for i in range(32, 127))
    allowed.add("\n")

    errors = []

    for i, (q, a) in enumerate(PAIRS):
        text = q + "\n" + a + "\n"

        if any(c not in allowed for c in text):
            errors.append((i, "non-ASCII character", repr(text)))

        if len(text) >= 128:
            errors.append((i, f"too long: {len(text)} chars", repr(text)))

        if not q.strip():
            errors.append((i, "empty question", repr(text)))

        if not a.strip():
            errors.append((i, "empty answer", repr(text)))

    if errors:
        print("Dataset errors:")
        for error in errors:
            print(error)
    else:
        print(f"Dataset OK: {len(PAIRS)} Q&A pairs.")

    return errors


if __name__ == "__main__":
    validate()    
    