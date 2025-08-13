"use client";
import { SignUp } from '@clerk/nextjs';

export default function SignUpPage() {
  return (
    <div className="min-h-screen bg-[#101624] flex items-center justify-center px-4">
      <SignUp 
        appearance={{
          baseTheme: undefined,
          variables: {
            colorPrimary: '#ebc480',
            colorBackground: '#181f32',
            colorInputBackground: '#f5f6fa',
            colorInputText: '#232b3e',
            colorText: '#f5f6fa',
            colorTextSecondary: '#a0aec0',
            colorDanger: '#f87171',
            colorSuccess: '#86efac',
            colorNeutral: '#a0aec0',
            borderRadius: '0.25rem',
            fontFamily: 'Inter, Geist, Segoe UI, Arial, sans-serif',
            fontSize: '0.75rem',
            spacingUnit: '0.5rem',
          },
          elements: {
            rootBox: 'w-full max-w-xs',
            card: 'bg-[#181f32] shadow-lg rounded-lg p-3',
            headerTitle: 'text-[#f5f6fa] text-lg font-semibold text-center mb-2',
            headerSubtitle: 'text-[#a0aec0] text-center mb-2 text-xs',
            socialButtonsBlockButton: 'bg-[#ebc480] hover:bg-[#ffe7a0] text-[#232b3e] rounded-sm font-medium transition py-1 text-xs',
            socialButtonsBlockButtonText: 'font-medium text-xs',
            dividerLine: 'bg-[#a0aec0] my-1',
            dividerText: 'text-[#a0aec0] text-xs',
            formButtonPrimary: 'w-full bg-[#ebc480] text-[#232b3e] py-1 rounded-sm font-medium hover:bg-[#ffe7a0] transition text-xs',
            formFieldInput: 'mt-0.5 mb-1.5 block w-full px-2 py-1 border border-[#a0aec0] rounded-sm shadow-sm focus:outline-none focus:ring-[#ebc480] focus:border-[#ebc480] bg-[#f5f6fa] text-[#232b3e] text-xs',
            formFieldLabel: 'block text-xs font-medium text-[#f5f6fa] mb-0.5',
            formFieldInputShowPasswordButton: 'text-[#a0aec0] hover:text-[#ebc480] text-xs',
            identityPreviewText: 'text-[#f5f6fa] text-xs',
            identityPreviewEditButton: 'text-[#ebc480] hover:text-[#ffe7a0] text-xs',
            formResendCodeLink: 'text-[#ebc480] hover:underline text-xs',
            footerActionLink: 'text-[#ebc480] hover:underline text-xs',
            footerActionText: 'text-xs text-[#a0aec0]',
            alertClerkError: 'text-[#f87171] text-xs',
            formFieldErrorText: 'text-[#f87171] text-xs mt-0',
            otpCodeFieldInput: 'px-2 py-1 border border-[#a0aec0] rounded-sm focus:border-[#ebc480] bg-[#f5f6fa] text-[#232b3e] text-xs',
            formFieldSuccessText: 'text-[#86efac] text-xs',
            verificationLinkStatusBox: 'bg-[#232b3e] border border-[#a0aec0] rounded-sm p-1',
            verificationLinkStatusText: 'text-[#f5f6fa] text-xs',
            // HIDE THE CLERK BRANDING
            footer: 'hidden',
            footerPages: 'hidden',
            footerPagesLink: 'hidden',
            // Hide password requirements to save space
            formFieldRequirements: 'hidden',
            formFieldRequirementList: 'hidden',
            formFieldRequirement: 'hidden',
            // Make form more compact
            form: 'space-y-1',
            formFieldRow: 'space-y-1',
          }
        }}
        afterSignUpUrl="/"
        signInUrl="/sign-in"
      />
    </div>
  );
} 