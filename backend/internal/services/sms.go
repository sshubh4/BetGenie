package services

import "fmt"

func SendSMS(to, message string) error {
    // TODO: implement Twilio SMS send
    fmt.Printf("send SMS to %s\n", to)
    return nil
}