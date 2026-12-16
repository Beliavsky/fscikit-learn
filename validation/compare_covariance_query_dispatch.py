"""Retain every Mahalanobis case from the public pairwise dispatch oracle."""
import compare_pairwise_dispatch as reference
original=reference.cases
reference.cases=lambda:(c for c in original() if c.get('metric')==24)
if __name__=='__main__':reference.main()
