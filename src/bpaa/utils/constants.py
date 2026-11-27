"""RNA alphabets."""
BASES = ['A', 'C', 'G', 'U']
WC_COMP = {'A': 'U', 'U': 'A', 'G': 'C', 'C': 'G'}
WOBBLE_COMP = {'G': 'U', 'U': 'G'}
COMP = {'A': ['U'], 'C': ['G'], 'G': ['C', 'U'], 'U': ['A', 'G']}
WC_COMP_LIST = {'A': ['U'], 'C': ['G'], 'G': ['C'], 'U': ['A']}
WOBBLE_COMP_LIST = {'A': [], 'C': [], 'G': ['U'], 'U': ['G']}
WC_PAIRS = {('A', 'U'), ('U', 'A'), ('G', 'C'), ('C', 'G'), ('G', 'U'), ('U', 'G')}
