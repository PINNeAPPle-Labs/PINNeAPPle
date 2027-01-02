from pathlib import Path
import sys
import cantilever_dic as study
study.levels=[(96,4,2),(144,4,2),(144,6,4)]
study.run(Path(sys.argv[1]))

