from typing import Callable

from presidio_analyzer import EntityRecognizer


def _get_predefined_recognizers(language: str) -> list[Callable[..., EntityRecognizer]]:
    from .jp_additional_recognizers import (
        JpAddressRecognizer,
        JpConfidentialClassificationRecognizer,
        JpCreditCardJcbRecognizer,
        JpCreditCardRecognizer,
        JpDisabilityCertificateRecognizer,
        JpEmploymentInsuranceNumberRecognizer,
        JpEraDateRecognizer,
        JpHealthInsuranceNumberRecognizer,
        JpHonorificFullNameRecognizer,
        JpInvoiceRegNumberRecognizer,
        JpMeishiBlockRecognizer,
        JpPatentApplicationNumberRecognizer,
        JpPhoneNumberRecognizer,
        JpSecurityClearanceMarkRecognizer,
        JpSocialInsuranceOfficeIdRecognizer,
        JpVehicleVinPlateRecognizer,
        JpYuchoAccountRecognizer,
        JpZenginBankRoutingRecognizer,
    )
    from .jp_bank_account_recognizer import JpBankAccountRecognizer
    from .jp_basic_pension_recognizer import JpBasicPensionRecognizer
    from .jp_corporate_number_recognizer import JpCorporateNumberRecognizer
    from .jp_driver_license_recognizer import JpDriverLicenseRecognizer
    from .jp_my_number_recognizer import JpMyNumberRecognizer
    from .jp_passport_recognizer import JpPassportRecognizer
    from .jp_postal_code_recognizer import JpPostalCodeRecognizer
    from .jp_residence_card_recognizer import (
        JpResidenceCardRecognizer,
        JpSpecifiedResidenceCardRecognizer,
    )

    jp_recognizers = [
        JpMyNumberRecognizer,
        JpCorporateNumberRecognizer,
        JpDriverLicenseRecognizer,
        JpPassportRecognizer,
        JpResidenceCardRecognizer,
        JpSpecifiedResidenceCardRecognizer,
        JpBasicPensionRecognizer,
        JpBankAccountRecognizer,
        JpPostalCodeRecognizer,
        JpHealthInsuranceNumberRecognizer,
        JpYuchoAccountRecognizer,
        JpZenginBankRoutingRecognizer,
        JpDisabilityCertificateRecognizer,
        JpPhoneNumberRecognizer,
        JpAddressRecognizer,
        JpCreditCardRecognizer,
        JpCreditCardJcbRecognizer,
        JpConfidentialClassificationRecognizer,
        JpHonorificFullNameRecognizer,
        JpMeishiBlockRecognizer,
        JpInvoiceRegNumberRecognizer,
        JpEmploymentInsuranceNumberRecognizer,
        JpSocialInsuranceOfficeIdRecognizer,
        JpEraDateRecognizer,
        JpVehicleVinPlateRecognizer,
        JpPatentApplicationNumberRecognizer,
        JpSecurityClearanceMarkRecognizer,
    ]

    if language == "zh":
        from .zh import CryptoRecognizer, EmailRecognizer, IpRecognizer, PhoneRecognizer

        return [
            CryptoRecognizer,
            PhoneRecognizer,
            EmailRecognizer,
            IpRecognizer,
            *jp_recognizers,
        ]
    from .ae_emirates_id_recognizer import AeEmiratesIdRecognizer
    from .credit_card_recognizer import CreditCardRecognizer
    from .in_aadhaar_recognizer import InAadhaarRecognizer
    from .in_bank_account_recognizer import InBankAccountRecognizer
    from .in_driving_license_recognizer import InDrivingLicenseRecognizer
    from .in_ifsc_recognizer import InIfscRecognizer
    from .in_pan_recognizer import InPanRecognizer
    from .in_passport_recognizer import InPassportRecognizer
    from .in_tan_recognizer import InTanRecognizer
    from .in_upi_recognizer import InUpiRecognizer
    from .nrp_recognizer import NrpRecognizer
    from .pesel_number_recognizer import PeselNumberRecognizer
    from .phone_recognizer import PhoneRecognizer

    return [
        CreditCardRecognizer,
        PhoneRecognizer,
        InAadhaarRecognizer,
        InDrivingLicenseRecognizer,
        InBankAccountRecognizer,
        InIfscRecognizer,
        InPanRecognizer,
        InPassportRecognizer,
        PeselNumberRecognizer,
        InUpiRecognizer,
        InTanRecognizer,
        *jp_recognizers,
        AeEmiratesIdRecognizer,
        NrpRecognizer,
    ]


__all__ = [
    "_get_predefined_recognizers",
]
