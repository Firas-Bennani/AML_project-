import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.audit import log_action
from app.auth import hash_password
from app.database import get_db
from app.dependencies import get_current_user, required_role
from app.models.user import User, UserRole
from app.schemas.user import UserCreate, UserOut

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("/me", response_model=UserOut)
def read_me(current_user: User = Depends(get_current_user)):
    return current_user


@router.post("/", response_model=UserOut, status_code=201)
def create_user(
    payload: UserCreate,
    db: Session = Depends(get_db),
    admin: User = Depends(required_role([UserRole.ADMIN])),
):
    """Only an administrator creates accounts and chooses their role."""
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(status_code=400, detail="A user with this email already exists")
    user = User(id=str(uuid.uuid4()), name=payload.name, email=payload.email,
                password_hash=hash_password(payload.password), role=payload.role)
    db.add(user)
    db.commit()
    log_action(db, "CREATE_USER", admin.id, "USER", user.id, f"{user.email} as {user.role.value}")
    db.refresh(user)
    return user
