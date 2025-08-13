package models

import (
    "time"
    "github.com/google/uuid"
)

type Pick struct {
    ID          uuid.UUID `gorm:"type:uuid;default:uuid_generate_v4();primaryKey"`
    UserID      uuid.UUID `gorm:"type:uuid;index;not null"`
    Description string
    Action      string
    Result      string    // "win"/"loss"/"pending"
    Confidence  float32
    Units       float32
    CreatedAt   time.Time
    UpdatedAt   time.Time
}