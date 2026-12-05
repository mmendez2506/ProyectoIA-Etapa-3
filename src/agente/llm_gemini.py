# Etapa 3 · Inteligencia Artificial
# Integrantes: María Félix Méndez Abarca y Jozafath Pérez Fernández
# Qué hace: Modelo de lenguaje alternativo (Gemini, capa gratuita) para el agente.
"""Conexión con Gemini para el agente. Hace lo mismo que LLMAnthropic en asesor.py: recibe el historial,
llama a las herramientas y devuelve texto o llamadas. Se usa con la variable GEMINI_API_KEY."""
import json
import os
import time
import uuid


class CuotaAgotada(Exception):
    """Se acabaron las peticiones diarias de la capa gratuita."""


class LLMGemini:
    """Modelo de lenguaje de Google (capa gratuita de la API de Gemini). Hace lo mismo que LLMAnthropic:
    recibe el historial, llama a las herramientas y devuelve texto o llamadas."""

    def __init__(self, modelo=None):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise SystemExit('Falta instalar el paquete:  pip install google-genai')
        clave = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        if not clave:
            raise SystemExit('Falta la variable GEMINI_API_KEY (o usa --simulado para probar sin API).')
        self.tipos = types
        self.cliente = genai.Client(api_key=clave)
        self.nombre = modelo or os.environ.get('AGENTE_MODELO') or 'gemini-3.8-flash'
        self.llamadas = 0   # peticiones hechas al modelo (la capa gratuita tiene un tope diario)
        self.crudo = {}     # id de la primera llamada -> respuesta original del modelo (guarda sus firmas internas)

    def _contenidos(self, mensajes):
        t = self.tipos
        nombres, salida = {}, []
        for m in mensajes:
            c = m['content']
            if m['role'] == 'user':
                if isinstance(c, str):
                    salida.append(t.Content(role='user', parts=[t.Part(text=c)]))
                else:
                    partes = [t.Part.from_function_response(name=nombres.get(b['tool_use_id'], 'herramienta'),
                                                            response=json.loads(b['content']))
                              for b in c if b.get('type') == 'tool_result']
                    salida.append(t.Content(role='user', parts=partes))
                continue
            if isinstance(c, str):
                salida.append(t.Content(role='model', parts=[t.Part(text=c)]))
                continue
            usos = [b for b in c if b.get('type') == 'tool_use']
            for b in usos:
                nombres[b['id']] = b['name']
            if usos and usos[0]['id'] in self.crudo:
                salida.append(self.crudo[usos[0]['id']])
                continue
            partes = [t.Part(text=b['text']) for b in c if b.get('type') == 'text']
            partes += [t.Part(function_call=t.FunctionCall(name=b['name'], args=b['input'])) for b in usos]
            salida.append(t.Content(role='model', parts=partes))
        return salida

    def paso(self, sistema, mensajes, herramientas):
        t = self.tipos
        config = t.GenerateContentConfig(
            system_instruction=sistema, temperature=0, max_output_tokens=1200,
            tools=[t.Tool(function_declarations=[
                dict(name=h['name'], description=h['description'], parameters=h['input_schema']) for h in herramientas])],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True))
        contenidos = self._contenidos(mensajes)
        for intento in range(6):
            try:
                r = self.cliente.models.generate_content(model=self.nombre, contents=contenidos, config=config)
                self.llamadas += 1
                break
            except Exception as e:
                if '429' in str(e) and 'PerDay' in str(e):
                    raise CuotaAgotada(f'Se acabó la cuota diaria del modelo {self.nombre}.')
                # la capa gratuita limita las peticiones por minuto y a veces el servidor está saturado (503):
                # en esos casos se espera un rato y se reintenta
                temporal = any(k in str(e) for k in ('429', 'RESOURCE_EXHAUSTED', '503', 'UNAVAILABLE', 'INTERNAL', 'overloaded'))
                if intento < 5 and temporal:
                    time.sleep(15 * (intento + 1))
                    continue
                raise
        if not r.candidates or not r.candidates[0].content:
            return dict(texto='', llamadas=[])
        contenido = r.candidates[0].content
        partes = contenido.parts or []
        texto = ''.join(p.text for p in partes if p.text and not getattr(p, 'thought', False))
        llamadas = []
        for p in partes:
            if p.function_call:
                llamadas.append(dict(id=p.function_call.id or uuid.uuid4().hex[:10], nombre=p.function_call.name,
                                     args=dict(p.function_call.args or {})))
        if llamadas:
            self.crudo[llamadas[0]['id']] = contenido
        return dict(texto=texto, llamadas=llamadas)


