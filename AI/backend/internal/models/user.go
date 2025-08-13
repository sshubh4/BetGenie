// internal/models/user.go
package models

import (
    "time"
    "github.com/google/uuid"
    "gorm.io/datatypes"
)

type User struct {
    ID              uuid.UUID      `gorm:"type:uuid;default:uuid_generate_v4();primaryKey"`
    Role            string         `gorm:"not null"`
    Plan            string         `gorm:"not null"`
    Username        string         `gorm:"uniqueIndex;not null"`
    PasswordHash    string         `gorm:"not null"`
    Email           string         `gorm:"uniqueIndex;not null"`
    IsEmailVerified bool           `gorm:"default:false"`
    PhoneNumber     string
    Notifications   datatypes.JSON
    CreatedAt       time.Time
    UpdatedAt       time.Time
}
