# Wav2Vec2_MDD
A mispronunciation detection and diagnosis system that fine-tunes Wav2Vec2 on combinations of native and native speech corpora. Evaluation is performed using beam search decoding and Levenshtein distance. 
$$
\text{lev}(a, b) = \begin{cases} 

|a| & \text{if } |b| = 0, \\
|b| & \text{if } |a| = 0, \\
\text{lev}(\text{tail}(a), \text{tail}(b)) & \text{if } a[0] = b[0], \\
1 + \min \begin{cases} 
\text{lev}(\text{tail}(a), b) \\
\text{lev}(a, \text{tail}(b)) \\
\text{lev}(\text{tail}(a), \text{tail}(b)) 
\end{cases} & \text{otherwise.}
\end{cases}
$$

<img width="1864" height="1284" alt="wav2vec2-architecture-flowchart drawio" src="https://github.com/user-attachments/assets/c0c7ad9c-6ad9-4bd6-a892-f1b1a5a855d3" />
