package db

import (
    "github.com/jswax/BetGenie/internal/config"
    "github.com/jswax/BetGenie/internal/models"
    "gorm.io/driver/postgres"
    "gorm.io/gorm"
)

var DB *gorm.DB

func Init() error {
    dsn := config.Get("DB_DSN")
    db, err := gorm.Open(postgres.Open(dsn), &gorm.Config{})
    if err != nil {
        return err
    }
    if err := db.AutoMigrate(
        &models.User{},
        &models.CreditCard{},
        &models.Pick{},
    ); err != nil {
        return err
    }
    DB = db
    return nil
}