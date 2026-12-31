from pydantic import BaseModel, EmailStr, field_validator
from datetime import datetime
from app.models.user import UserRole


class UserCreate(BaseModel):
    """Used by an administrator; there is no public sign-up."""

    name: str
    email: EmailStr
    password: str
    role: UserRole = UserRole.ANALYST

    @field_validator("password")
    def pasword_must_be_strong(cls, value):
        if len(value) < 8:
            raise ValueError("Password must be at least 8 characters.")
        if not any(c.isupper() for c in value):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not any(c.isdigit() for c in value):
            raise ValueError("Password must contain at least one number")
        return value


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: str
    name: str
    email: str
    role: UserRole
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
