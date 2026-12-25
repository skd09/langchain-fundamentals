from pydantic import BaseModel, EmailStr, Field, ValidationError
from typing import Optional

class Student(BaseModel):
    name: str = 'John Doe'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='Decimal value representing the CGPA of the student')


new_student = {'name': 'Sharvari', 'age': '31', 'email': 'abc@gmail.com', 'cgpa': 5} #Type Coerce i.e pydantic converts '32' -> 32

try:
    student = Student(**new_student)
    print(dict(student))
except ValidationError as e:
    print('Validation error', e.json())
