def normalize_country(country: str) -> str:
    """
    Convierte nombre de país o código ISO a código de 2 letras del dataset.
    Retorna None si no se puede resolver (safe: evita filtrar por país incorrecto).
    """
    if not country:
        return None

    mapping = {
        "mexico": "MX", "méxico": "MX",
        "ecuador": "EC",
        "colombia": "CO",
        "chile": "CL",
        "peru": "PE", "perú": "PE",
        "argentina": "AR",
        "brasil": "BR", "brazil": "BR",
        "costa rica": "CR",
        "uruguay": "UY",
        # Códigos ISO directos (el LLM a veces ya los devuelve en mayúsculas)
        "mx": "MX", "co": "CO", "br": "BR", "ar": "AR",
        "cl": "CL", "pe": "PE", "ec": "EC", "cr": "CR", "uy": "UY",
    }

    code = mapping.get(country.lower())
    if code:
        return code

    # Último intento: 2 letras en mayúsculas → asumir código ISO válido
    upper = country.upper()
    if len(upper) == 2 and upper.isalpha():
        return upper

    return None  # No reconocido → no filtrar por país