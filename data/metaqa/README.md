# MetaQA vanilla data used in this project

The seven text files in this directory are a redistribution of the public
MetaQA benchmark (Zhang et al., AAAI 2018). They are kept unchanged from the
`camazlucas/MetaQA` mirror so that every number in the report can be
recomputed from the repository alone.

- Source paper: Yuyu Zhang, Hanjun Dai, Zornitsa Kozareva, Alexander Smola,
  and Le Song. *Variational Reasoning for Question Answering with Knowledge
  Graph*. AAAI 2018. DOI: 10.1609/aaai.v32i1.12057.
- Original authors' code: https://github.com/yuyuz/MetaQA
- Data copy used: https://huggingface.co/datasets/camazlucas/MetaQA
- Task: answer natural-language questions by path reasoning over the provided
  movie knowledge graph; 1-, 2-, and 3-hop vanilla splits are separate.

`kb_kb.txt` contains tab-separated `head<TAB>relation<TAB>tail` triples.
Question files contain `question<TAB>answer1|answer2|...`; the topic entity is
marked with square brackets. Some entity strings contain legacy accent
encoding from the original release and are left intact.

The project code and original manuscript are under the root MIT licence.
MetaQA data and the cited pretrained models retain their own terms.
