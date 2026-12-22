# Polylode

[English](../../README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español** · [Français](README.fr.md) · [Deutsch](README.de.md)

**[Descargar la última versión](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest)** ·
**[Guía paso a paso (en inglés)](../guide.md)** ·
[Compilar desde el código](#compilar-desde-el-código)

## Descripción

Polylode lee los modelos de personajes de los juegos instalados en tu PC y los escribe como archivos con texturas y
esqueleto: glTF (`.glb`), FBX y Blender (`.blend`). Es un programa de escritorio para Windows: escanea un juego, mira un
modelo en 3D, marca los que quieras y expórtalos.

[![Vídeo de presentación](../../Description/Images/intro_en.webp)](../../Description/Videos/intro_en.mp4)

**[▶ Ver el vídeo de presentación](../../Description/Videos/intro_en.mp4)** — Desde encontrar un juego hasta el archivo terminado, en un minuto aproximadamente.

| | |
|---|---|
| ![Escaneo de una instalación](../../Description/Images/scan.png) | ![La lista de modelos y la vista previa en 3D](../../Description/Images/preview.png) |
| *Escaneo de una instalación* | *La lista de modelos y la vista previa en 3D* |
| ![Exportación de varios modelos](../../Description/Images/export.png) | ![El visor de modelos](../../Description/Images/viewer.png) |
| *Exportación de varios modelos* | *El visor de modelos* |

La interfaz está en inglés, chino tradicional, chino simplificado, japonés y coreano. Esta página usa los nombres en inglés.

## Juegos compatibles

| Juego | Qué obtienes | Qué necesitas |
|---|---|---|
| Arknights: Endfield | Todos los personajes jugables | La instalación |
| Girls' Frontline 2: Exilium | Los atuendos de todos los personajes jugables | La instalación |
| Wuthering Waves | Los modelos de presentación de todos los personajes jugables | La instalación y un archivo de claves AES |
| Silver Palace | Los modelos de todos los personajes jugables | La instalación y un archivo de claves AES; el archivo `.usmap` es opcional |
| Conversiones existentes | Modelos terminados en carpetas `*_Converted` | Esas carpetas; cada archivo se copia tras comprobar su SHA-256 |

Polylode no incluye archivos de juegos ni claves.

## Primeros pasos

Necesitas Windows 10 u 11 de 64 bits. Blender 4.x o 5.x solo hace falta para `.blend`.

1. **Descarga** `Polylode-<versión>-windows-x64.zip` desde
   [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases), descomprímelo donde quieras y ejecuta
   `Polylode.exe`. No se instala nada y todo lo necesario está en la carpeta.
2. **Busca tus juegos.** Abre **Settings**, elige una carpeta de salida y pulsa **Find games in Steam**, o selecciona tú
   mismo la instalación.
3. **Escanea.** Abre la página de un juego y pulsa **Scan install**. El primer escaneo de cada juego es el lento; la lista
   se guarda y vuelve a aparecer en el siguiente inicio.
4. **Mira la vista previa.** Selecciona una fila y pulsa **Preview**. Arrastra con el botón izquierdo para girar, con el
   derecho para desplazar y usa la rueda para el zoom.
5. **Exporta.** Marca los modelos y pulsa **Export ticked models**. Los archivos quedan en
   `<carpeta de salida>\<juego>\<id del modelo>\`.

## Cómo se usa

### Escanear

| Juego | El primer escaneo |
|---|---|
| Arknights: Endfield | Crea un índice de la instalación por lotes: decenas de minutos. Puedes detenerlo cuando quieras; el siguiente escaneo continúa |
| Girls' Frontline 2 | Indexa los archivos del juego: unos minutos |
| Wuthering Waves | Lee las tablas de personajes de los archivos comprimidos |
| Silver Palace | Abre los archivos cifrados y comprueba las piezas de cada personaje |

Los escaneos posteriores reutilizan ese trabajo hasta que el juego se actualice. **Stop scan** detiene un escaneo a medias, y
la lista anterior sigue ahí hasta que termine uno nuevo.

### Claves AES

Los archivos de Wuthering Waves y Silver Palace están cifrados. Polylode necesita las claves de tu versión del juego: un
archivo JSON con `mainKey` y `dynamicKeys`. Antes del primer escaneo, vista previa o exportación lo busca junto al
programa, en `%LOCALAPPDATA%\Polylode`, en la carpeta de instalación y la superior, y en Descargas, Documentos y el
Escritorio. Si no encuentra ninguno, te pide que elijas un archivo o pegues una clave.

La página de Wuthering Waves ofrece dos formas más: **Discover AES keys** busca en tus propios archivos del juego (no
funciona con todas las versiones) y **Download public AES keys…** las obtiene de un proyecto de terceros si lo aceptas.
Ambas comprueban las claves con tu instalación antes de guardarlas.

### Vista previa

La primera vista previa de un modelo lo convierte, lo que tarda de segundos a unos minutos; después se abre al instante.
Los personajes con poses o expresiones tienen un menú para cada una, y la expresión se mantiene sobre la pose elegida.
**Shading** cambia entre luz de estudio y una aproximación al aspecto del juego. **Save GLB as…** guarda el archivo, y
**Convert again** lo crea de nuevo después de actualizar Polylode o el juego.

### Exportar

La cola y el registro se abren al empezar, y se convierten varios modelos a la vez (**Settings → Exports at once**).

- **Stop all** y **Retry failed** actúan sobre toda la cola; haz clic derecho en una fila para actuar solo sobre ella.
- El registro explica por qué falló un modelo. Los demás continúan.
- Haz doble clic en un modelo terminado para abrirlo en el visor.

| Tecla | Acción | Tecla | Acción |
|---|---|---|---|
| Espacio | Marcar las filas seleccionadas | F5 | Escanear |
| Intro | Vista previa | Ctrl+J | Mostrar u ocultar la cola y el registro |
| Ctrl+F | Buscar | Ctrl+1 … Ctrl+9 | Cambiar de página |

### Ver y compartir

El **Model viewer** muestra los modelos de tu carpeta de salida y abre cualquier `.glb`, `.gltf`, `.fbx` u `.obj`. Suelta un
archivo en cualquier parte de la ventana o usa `Polylode.exe` como programa de «Abrir con». Tiene vistas fijas, malla de
alambre, fondo claro u oscuro y una lista de lo que contiene un glTF.

**Share on GitHub Pages…** publica archivos `.glb` como páginas web en tu propia cuenta de GitHub, donde cualquiera puede
girar el modelo en el navegador. En Discord el enlace aparece como una tarjeta con la imagen del modelo, y el sitio también
puede funcionar como Discord Activity. Todo lo que compartes es público, así que asegúrate de que puedes hacerlo. Los pasos
están en la [guía](../guide.md#share).

## Qué contienen los archivos

| Formato | Contiene | Para qué sirve |
|---|---|---|
| `.glb` | Las piezas que muestra el juego, con esqueleto, shape keys, poses, expresiones y texturas incrustadas | Visores web y cualquier programa 3D |
| FBX | El mismo modelo con sus piezas ocultas (niveles de detalle inferiores, otras versiones de una pieza), texturas incrustadas y un archivo de datos `.islandlife.json` | Blender, Unity, Maya |
| `.blend` | Como el FBX, con las capas de material como capas reales | Blender |

- Polylode escribe `.glb` y FBX por sí mismo. Con Blender configurado, además vuelve a leer cada archivo en él para comprobarlo.
- Los materiales siguen las reglas leídas de los shaders de cada juego: recortes, transparencia, brillos de los ojos y
  emisión. Los efectos que esos formatos no admiten se integran en las texturas.
- `.islandlife.json` guarda lo que no cabe en un FBX: la tabla de huesos humanoides, los valores originales de los
  materiales, y las cadenas oscilantes con sus colisionadores. Un valor que el juego no da se marca como ausente, nunca se adivina.
- Las exportaciones de Silver Palace incluyen también una carpeta `.shaders` con las texturas y el sombreado de personaje
  para Blender. En los demás juegos se activa en Settings.

## Si algo falla

| Qué ves | Qué hacer |
|---|---|
| Un diálogo pide un archivo antes de escanear, previsualizar o exportar | No se encontró un archivo necesario. En Wuthering Waves y Silver Palace es el archivo de claves AES: elígelo o pega la clave |
| «… is not set» o «… does not exist» | Corrige esa ruta en **Settings** |
| No hay archivo `.blend` | Indica el ejecutable de Blender en **Settings** |
| El juego se actualizó | Escanéalo otra vez y usa **Convert again** en las vistas previas antiguas |
| Cualquier otra cosa | Abre **Queue and log**: conserva todas las líneas que imprimió la tarea |

Los ajustes y las cachés están en `%LOCALAPPDATA%\Polylode`.

## Compilar desde el código

Necesitas Windows y Python 3.14. Para el programa empaquetado, también el compilador de C++ de Visual Studio y un runtime de
.NET 10.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor                # ejecutarlo desde el código
.venv\Scripts\python -m pytest tests                      # pruebas
.venv\Scripts\python build.py --dotnet <carpeta dotnet>   # dist\Polylode\Polylode.exe y su autocomprobación
```

`build.py` reemplaza `dist\Polylode`. El programa empaquetado necesita además el lector de Unreal Engine, que se compila antes
con [`tools/wuwa_cli`](../../tools/wuwa_cli/README.md).

> [!WARNING]
> Si `silverpalace-keys.json` está junto a `build.py`, la compilación lo copia en el paquete en texto plano. No entregues ese
> paquete a nadie.

El trabajo va a `dev`. Un push a `main` compila y publica una versión.

| Documento (en chino tradicional) | Contenido |
|---|---|
| [docs/architecture.md](../architecture.md) | Cómo está organizado el programa |
| [docs/tools.md](../tools.md) | Líneas de comandos, carpetas, compilación y comprobaciones, y un índice de las demás notas |
| [docs/TODO.md](../TODO.md) | Lo que queda pendiente |

## Licencia y contenido

Polylode usa la GNU LGPL 2.1 ([LICENSE](../../LICENSE)); el AnimeStudio que incluye usa la MIT
([tools/AnimeStudio/LICENSE](../../tools/AnimeStudio/LICENSE)). Convierte archivos de las instalaciones de tu propio
ordenador, y nada sale de él salvo que lo compartas. Úsalo solo con juegos que tengas y respeta sus condiciones. Las capturas
muestran modelos convertidos de las instalaciones del autor.
