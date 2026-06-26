from pydantic import BaseModel, Field
from typing import Optional, List


# base class to structure output
class Entry(BaseModel):
    """
    Dataclass defining the stucture of generated JSON outputs.
    """
    Header_Info: str = Field(description="Date for the log entry")
    Row_Time: str = Field(description="Time of activity entered")
    Description: str = Field(description="Activity at that timestamp")
    Remarks: Optional[str] = Field(description="Extra remarks about the activity")

# parent class for entries
class DailyLogs(BaseModel):
    """
    Parent Class wrapping Entry for multiple outputs.
    """
    entries: List[Entry]