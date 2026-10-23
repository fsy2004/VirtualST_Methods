"""Context-conditioned native measure: dense reference backend."""
from .contracts import MeasureSpec,HOnlyCase,TrainingCase
from .model import MolecularMeasure
from .objective import marginal_loss,allocation_loss
from .learning import FitConfig,fit
from .persistence import save,load

__all__=['MeasureSpec','HOnlyCase','TrainingCase','MolecularMeasure','marginal_loss','allocation_loss','FitConfig','fit','save','load']
