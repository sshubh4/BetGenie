package services

import "fmt"

func CreateCustomer(email string) (string, error) {
    // TODO: implement Stripe customer creation
    fmt.Printf("create stripe customer for %s\n", email)
    return "cus_123", nil
}