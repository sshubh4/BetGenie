package models

import (
    "time"
    "github.com/google/uuid"
)

type CreditCard struct {
    ID                    uuid.UUID ` + "`gorm:"type:uuid;default:uuid_generate_v4();primaryKey"`" + `
    UserID                uuid.UUID ` + "`gorm:"type:uuid;index"`" + `
    StripeCustomerID      string
    StripePaymentMethodID string
    CreatedAt             time.Time
    UpdatedAt             time.Time
}