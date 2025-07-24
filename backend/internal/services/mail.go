package services

import "fmt"

func SendEmail(to, subject, body string) error {
    // TODO: implement SMTP or API call
    fmt.Printf("send email to %s\n", to)
    return nil
}
