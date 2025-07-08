package models

import (
    "time"
    "github.com/google/uuid"
)

type User struct {
    ID              uuid.UUID ` + "`gorm:"type:uuid;default:uuid_generate_v4();primaryKey"`" + `
    Role            string
    Plan            string
    Username        string    ` + "`gorm:"uniqueIndex"`" + `
    PasswordHash    string
    Email           string    ` + "`gorm:"uniqueIndex"`" + `
    IsEmailVerified bool
    PhoneNumber     string
    Notifications   string
    CreatedAt       time.Time
    UpdatedAt       time.Time
}