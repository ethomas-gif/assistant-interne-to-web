from fastapi import Depends, params

from api.security import require_caller

dependencies: tuple[params.Depends, ...] = (Depends(require_caller),)
