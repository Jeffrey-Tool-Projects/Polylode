# Polylode

[English](../../README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español** · [Français](README.fr.md) · [Deutsch](README.de.md)

**Guía paso a paso (en inglés):** [https://jeffrey-tool-projects.github.io/Polylode/](https://jeffrey-tool-projects.github.io/Polylode/)

Polylode extrae los modelos de personajes de los juegos que tienes instalados —*poly*gonos de la *lode* (veta)— y los
escribe como archivos con texturas y esqueleto que se abren en cualquier parte: glTF (`.glb`), FBX y Blender (`.blend`).
Es un programa de escritorio para Windows con ventana, una vista previa que se gira con el ratón y un visor de modelos.

| Juego | Qué lee | Notas |
|---|---|---|
| Arknights: Endfield | Todos los prefabs de personajes jugables | Los mapas de recursos se construyen desde tu instalación en el primer escaneo (por lotes comprobados y reanudables) y de nuevo tras una actualización |
| Girls' Frontline 2: Exilium | Todos los atuendos de personajes jugables | Solo raíces con su propia malla con skin y un esqueleto humano completo (sin mascotas, accesorios ni variantes vacías). Desde la 3.0, el prefab de un personaje deja vacías sus mallas y su `RoleMeshRes` las nombra por ruta de recurso; se vuelven a poner como las encuentra el juego, a través de su catálogo de Addressables, nunca por nombre. Un atuendo con piezas intercambiables se muestra como el juego lo viste por defecto; las otras versiones y los niveles de detalle menores van ocultos en el FBX y el .blend (el .glb solo lleva lo que se ve: Blender y la mayoría de visores ignoran la marca de oculto de glTF) |
| Wuthering Waves | Todos los modelos de presentación de personajes jugables | Necesita tu archivo de claves AES; el lector Unreal (construido desde `tools/wuwa_cli`) viene incluido; cada sección de material (pelo, cara, torso…) es una pieza propia |
| Silver Palace | Todos los modelos de héroe de personajes jugables (y escenas intermedias proporcionadas por el usuario) | Necesita tu archivo de claves AES (y opcionalmente un archivo `.usmap` para propiedades sin versión); usa el lector Unreal incluido (`tools/wuwa_cli`); ensambla cuerpo, cabeza, pelo y accesorios en un solo modelo, escribe mapas glTF MRA/normal estándar e incluye `.shaders` y texturas referenciadas (`texture_maps.json`) por defecto (`docs/silver_preview.md`) |
| Conversiones existentes | Modelos terminados en carpetas `*_Converted` | Se copian tras comprobar el SHA-256 de cada archivo |

## Capturas

La ventana en inglés, tomada de un escaneo y una vista previa reales con `tools/screenshots.py` (se ve Girls' Frontline 2).

| | |
|---|---|
| ![Escaneo de una instalación](../images/scan.png) | ![Un modelo y su vista previa](../images/preview.png) |
| *Escaneo: cada paso que se puede contar tiene su barra* | *La lista de modelos y su vista previa, encuadrada al modelo* |
| ![El visor de modelos](../images/viewer.png) | ![Ajustes](../images/settings.png) |
| *El visor de modelos y lo que contiene el archivo* | *Ajustes: carpetas de instalación, herramientas, salida e idioma* |

## Funciones

- **Escanear, marcar, exportar.** Cada juego tiene su página: escanea la instalación, busca, marca los modelos y expórtalos en una cola
  que convierte varios a la vez (dos por defecto). Cada escaneo y exportación corre en su propio proceso, así que un conversor que falla nunca tumba la ventana.
- **Encuentra tus instalaciones.** Antes de escanear ofrece las copias que encuentra en tus bibliotecas de Steam; la carpeta elegida puede ser la del
  juego, la de encima o una dentro de sus datos.
- **Tres formatos, dos sin Blender.** `.glb` y FBX los escribe Polylode (esqueleto, mallas con skin, shape keys, texturas incrustadas,
  transparencia); `.blend` necesita Blender. Con Blender configurado, cada archivo se vuelve a leer en él como comprobación.
- **Un archivo compañero para cada FBX.** Junto a `<nombre>.fbx` va `<nombre>.islandlife.json` (esquema versionado): la
  tabla de huesos humanoides del juego y de dónde sale (o por qué no la hay), los valores nativos de cada material y
  cada textura que el FBX no incrusta (copiada una vez a `textures/`, con su SHA-256 y espacio de color), el papel de
  cada ranura de material y por qué una pieza oculta está oculta (y, en cada modelo de GF2, si su prefab reproduce una línea de tiempo —el director de una cinemática— y las pistas de la línea de tiempo en el camino de cada pieza), dónde dibuja piel un material de Wuthering Waves que dibuja piel y ropa a la vez (leído del propio shader compilado del juego: el canal de máscara o el color de vértice y el umbral, o —donde decide un mapa de ID— los valores del mapa que son piel), qué renderers de GF2 son armas (los materiales de la tabla de armas), las expresiones (shape keys, y los controles faciales
  de Endfield como poses de huesos), las correcciones de pose de Wuthering Waves (los drivers RBF del esqueleto para las shape keys del hombro, con las tablas de pesos precalculadas del juego, y las poses del pelo al girar la cabeza) y los identificadores, la versión instalada y los hashes de los archivos de origen.
  Lo que el juego no indica se escribe como ausente, nunca se adivina.
  También guarda las cadenas que se balancean y sus colisionadores (`physics`): la tela de huesos de Endfield y los nodos KawaiiPhysics de Wuthering Waves — raíces, huesos, los parámetros del propio juego y cada colisionador colocado en su hueso (`docs/sidecar_physics.md`).
- **Materiales como los dibujan los juegos.** Recortes, transparencia, capas de sombra de ojos y de brillo ocular se escriben con las reglas leídas de los
  shaders de cada juego. Donde glTF/FBX no pueden mezclar una capa, su efecto se hornea en la textura de debajo; el `.blend` conserva las capas reales. En Wuthering Waves, la cobertura de los recortes sale de ejecutar el shader compilado del propio juego, y el pelaje con paralaje se construye como capas de mechones. Los materiales de efecto de Endfield (alas, brillos) se ejecutan con el shader compilado del juego y se hornean, y los mapas de emisión se escriben como emisión; un material que no se puede dibujar se hace invisible y se registra, nunca se pinta gris. Los ojos siguen el programa de ojos de cada juego: el brillo del iris y el matcap de Endfield y el programa de ojos de GF2 se hornean en la textura del ojo para glTF/FBX (visto de frente); los brillos de los ojos de Wuthering Waves salen de ejecutar el base pass compilado del ojo como un color base iluminado y una emisión sin iluminar; la vista previa dibuja los tres, y el archivo complementario del FBX conserva el mapa sin hornear y los valores del programa.
- **Vista previa antes de exportar.** Selecciona una fila y pulsa Vista previa (o doble clic): el modelo se convierte a `.glb` en una caché y se
  muestra junto a la lista; botón izquierdo para girar, derecho para desplazar, rueda para acercar. Las poses de un personaje y sus
  expresiones tienen un menú cada una, con la expresión mantenida sobre la pose. **Save GLB** guarda directamente el `.glb` original en caché y **Convert again** la rehace tras actualizar el programa o los archivos del juego. Los modelos de Silver Palace también incluyen un modo de vista previa de materiales dedicado (`docs/silver_preview.md`).
- **Visor de modelos.** Lista todos los modelos de tu carpeta de salida y abre cualquier `.glb`, `.gltf`, `.fbx` u `.obj` (arrastrado, elegido o
  pasado como `Polylode.exe <archivo>` para usarlo en «Abrir con»): vistas frontal, trasera, laterales y superior, malla de alambre, fondo claro u
  oscuro, intensidad de la luz y el contenido de un glTF. Los modelos de la lista pueden enviarse a la papelera, varios a
  la vez.
- **Compartir en Discord mediante GitHub Pages.** Discord no muestra modelos 3D, así que **Share on GitHub Pages…**
  del visor escribe el `.glb` mostrado, o todos los seleccionados, en tu propio sitio de GitHub Pages, cada uno como una
  página que lo gira en cualquier navegador, los sube en un solo commit y copia los enlaces; pegado en Discord, un enlace se ve
  como una tarjeta con la imagen del modelo.
- **Cinco idiomas.** English, 繁體中文, 简体中文, 日本語 y 한국어; sigue el idioma del sistema hasta que elijas uno en Ajustes, y el cambio es inmediato.

## Descarga

Descarga el último `Polylode-<versión>-windows-x64.zip` de [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases), descomprímelo donde quieras y
ejecuta `Polylode.exe`. Lleva todo lo que necesita: AnimeStudio (para Endfield), el lector Unreal (para Wuthering Waves y Silver Palace), un runtime de .NET 10, el importador de glTF y un OpenGL por
software para equipos sin controlador de GPU.

Requisitos: Windows 10 u 11 de 64 bits. Blender 4.x o 5.x solo para `.blend`.

## Guía de uso

La ventana está en inglés, chino, japonés y coreano; esta guía nombra los botones como los muestra la ventana en inglés.

### 1. Primer arranque

Descomprime la release donde quieras y ejecuta `Polylode.exe`. La ventana sigue el idioma de Windows; elige otro en
**Settings → Language** y cambia al momento. Los ajustes se guardan mientras escribes y viven, con todas las cachés, en
`%LOCALAPPDATA%\Polylode`. Si usaste el extractor cuando formaba parte de IslandLife, sus ajustes, mapas de recursos de
Endfield, índice de GF2 y almacenes se trasladan en el primer arranque, así que nada se vuelve a construir.

### 2. Ajustes

- **Carpeta de salida** — adónde van las exportaciones, una carpeta por modelo: `<salida>\<juego>\<id del modelo>\`.
- **Formatos** — `.glb`, FBX y `.blend`; marca los que quieras.
- **Poses** y **Expressions** — las poses de exhibición de un personaje y sus expresiones (shape keys; los controles y
  ajustes faciales de Endfield), escritas en su `.glb` como animaciones propias; cada una se puede desactivar.
- **Character shading** — para Silver Palace, **Silver Palace — include character shaders and textures** está activado por defecto: cada exportación formal escribe además `<modelo>.shaders` (con texturas referenciadas y `texture_maps.json`) y, con Blender configurado, un `.shaded.blend`. Para Endfield, GF2 y Wuthering Waves, el sombreado de Blender permanece desactivado salvo que lo marques (minutos por modelo).
- **Exports at once** — cuántos modelos convierte la cola de exportación a la vez (1–4, dos por defecto).
- **Ejecutable de Blender** — opcional. Solo hace falta para `.blend`; si está puesto, cada `.glb` y FBX también se
  vuelve a leer en Blender como comprobación.
- **Carpetas de instalación** — pueden quedar vacías: el escaneo pregunta por cada una y ofrece las copias que encuentra
  en tus bibliotecas de Steam. Vale la carpeta del juego, la de encima o una dentro de sus datos. Un ✓ marca una ruta que existe.
- **Herramientas** — déjalas vacías para usar lo que trae el programa: AnimeStudio (Endfield), el lector Unreal (Wuthering Waves y Silver Palace) y el runtime de .NET. Tanto Wuthering Waves como Silver Palace necesitan además tu **archivo de claves AES** (un JSON con `mainKey` y `dynamicKeys` de tu versión del cliente; Silver Palace también admite un archivo de mapeo `.usmap` opcional): sus archivos están cifrados y la clave es tuya, no algo que el programa pueda incluir. Antes del primer escaneo, vista previa o exportación busca un archivo de claves que ya tengas —junto al programa, en su carpeta de datos, en la carpeta de instalación y la de encima, en Descargas, Documentos y Escritorio (para Silver Palace, archivos cuyo nombre contenga `silver`)— y solo lo pide si no encuentra ninguno.

### 3. Escanear

Abre la página de un juego y pulsa **Scan install**. La barra bajo la línea de estado nombra el paso y lo cuenta cuando
puede. Lo que cuesta un primer escaneo:

- **Arknights: Endfield** construye sus mapas de recursos desde la instalación: decenas de minutos, por lotes. Cerrar el
  programa a medias no pierde nada; el siguiente escaneo continúa.
- **Girls' Frontline 2** indexa los bundles (minutos) y comprueba qué raíces son modelos de personaje.
- **Wuthering Waves** lee sus tablas de personajes de los archivos.
- **Silver Palace** monta sus archivos cifrados con CUE4Parse usando tus claves AES (y `.usmap` opcional) y verifica las piezas de malla esquelética de cada personaje.

Los escaneos siguientes lo reutilizan todo hasta que el juego se actualice. Vuelve a escanear tras una actualización;
una vista previa o exportación de GF2 te avisa si la instalación cambió desde su escaneo.

### 4. Vista previa

Elige una fila —el buscador filtra por personaje, atuendo o id— y pulsa **Preview** o haz doble clic. La primera
vista previa de un modelo lo convierte (de segundos a un minuto, con su propia barra); después, seleccionar la fila lo
muestra desde la caché al instante. En la vista: **arrastrar con el izquierdo** gira, **con el derecho** desplaza y la
**rueda** acerca. Cada modelo se encuadra entero y centrado al cargarse.

Un personaje con poses reproduce la primera, y el menú **Pose** bajo la vista cambia entre ellas; la vista encuadra cada
pose donde coloca al personaje. Sus expresiones están en un menú **Expression** propio («None» primero): la elegida se
mantiene sobre la pose, así que se pueden ver juntas una pose y una expresión.

Una vista previa se queda como se hizo la primera vez. **Save GLB** copia directamente el `.glb` original previsualizado al archivo elegido. **Convert again** vuelve a convertir la fila elegida —tras
actualizar Polylode o el juego— y sustituye la guardada cuando la nueva termina; hasta entonces se conserva la anterior.

### 5. Exportar

Marca los modelos (la casilla **Select all** marca o desmarca todas las filas que muestra la búsqueda, y queda a medias
cuando solo lo están algunas) y pulsa **Export ticked models**. La cola de abajo hace a la vez tantos como permite
**Settings → Exports at once**: ⏳ en espera, ▶ en curso, ✓ escrito, ✗ falló —el registro de al lado dice por qué, cada
línea con su modelo cuando corren varios. La barra bajo la cola cuenta modelos; la de debajo muestra el paso de un modelo
que se está escribiendo. Cerrar la ventana durante una exportación pregunta antes.

### 6. Visor de modelos

El visor lista los modelos de tu carpeta de salida, los más nuevos primero. Con **Open file…**, soltando un archivo en
la ventana o iniciando `Polylode.exe <archivo>` (para usarlo en «Abrir con») puedes ver cualquier `.glb`, `.gltf`,
`.fbx` u `.obj`. **Front**, **Back**, **Left**, **Right** y **Top** giran el modelo; **Wireframe**, el botón de fondo y
**Light** cambian cómo se dibuja. El panel derecho lista lo que contiene un glTF —mallas, vértices, huesos, shape keys
y la mezcla de cada material— y marca un archivo escrito con reglas antiguas, que conviene exportar de nuevo.
**Delete…** envía los modelos seleccionados (Ctrl o Mayús + clic elige varios), sus archivos hermanos y sus carpetas de
texturas a la papelera.

### 7. Compartir en GitHub Pages (para Discord)

Discord no puede mostrar un modelo 3D: un `.glb` publicado allí es solo una descarga. Polylode comparte un modelo como una
página propia en un sitio de GitHub Pages de tu propia cuenta de GitHub; la página gira el modelo en cualquier navegador y su
enlace se ve en Discord como una tarjeta con la imagen del modelo. No se clona nada; solo un archivo de más de 12 MB necesita Git instalado para subirlo (la API de subida de GitHub rechaza peticiones mayores).

1. Abre un `.glb` en el visor, o selecciona varios (Ctrl o Mayús + clic), y pulsa **Share on GitHub Pages…**. Indica las
   direcciones donde los modelos serán públicos y pregunta antes de seguir. Puede empezar otro envío mientras uno está en
   curso: se turnan para escribir el sitio.
2. La primera vez abre en el navegador la página de inicio de sesión de GitHub y muestra un código corto (ya copiado):
   escríbelo y autoriza a Polylode. Solo pide `public_repo` (crear y escribir repositorios públicos) y guarda la autorización
   solo en este equipo, cifrada para tu usuario de Windows. **Settings → GitHub account → Sign out** la olvida; en GitHub,
   Settings → Applications la revoca.
3. Crea el repositorio público `polylode-models` en tu cuenta (una vez) y sube `models/<nombre>/` de cada modelo (el modelo,
   una imagen de tarjeta de 1200×630 dibujada como la vista previa, y la página) con la lista de modelos del sitio, en un
   solo commit.
4. El enlace queda copiado: `https://<cuenta>.github.io/polylode-models/models/<nombre>/`. La primera vez, si Pages aún no
   está activado en el repositorio, el mensaje ofrece **Open Pages settings**: elige **Deploy from a branch**, `main`,
   `/ (root)` y Save, una sola vez. (Activarlo desde el programa requeriría acceso a todos tus repositorios privados, y no lo pide.)
5. Pages tarda uno o dos minutos en actualizarse; después pega el enlace en Discord.

**Poses.** Un `.glb` exportado lleva todas las poses que reproducen sus pantallas de personaje: primero las poses que
se mantienen allí y después las transiciones entre ellas (los clips `ui` de un personaje de Endfield, decodificados de la
instalación la primera vez, en medio minuto; los clips fuera del combate de un atuendo de Girls' Frontline 2 —cuartel,
vestuario, dormitorio, final—, nombrados una vez en la primera exportación, unos minutos; los clips `CommonAnim/UiAnim`
de un personaje de Wuthering Waves sobre su propio esqueleto, decodificados con el lector de esta versión, uno anterior
los omite). La vista previa y la página compartida tienen un menú **Pose** para cambiar entre ellas, y la tarjeta muestra
la primera. **Settings → Poses** lo desactiva. Las expresiones (**Settings → Expressions**) se listan aparte, en un menú
**Expression**, y la elegida también se mantiene allí sobre la pose. Solo se escriben las claves que una pose
necesita (se omite una clave cuando el movimiento entre sus vecinas queda dentro de 0,1 mm y 0,01°), así que un modelo
con más de treinta poses queda muy por debajo de los 100 MB por archivo de GitHub.

¿Ya tienes un sitio de Pages? Pon su clon local en **Settings → GitHub Pages site folder**: entonces compartir confirma allí
y sube con Git.

¿Borraste la carpeta de un modelo en GitHub? **Update the site's list** en el visor vuelve a escribir la página principal y
la lista a partir de los modelos que siguen en el sitio; no se sube nada más que esos archivos.

Solo se puede compartir `.glb`, hasta 100 MB (el límite por archivo de GitHub); compartir de nuevo un modelo reemplaza su
página. Todo lo compartido es público: los modelos vienen de juegos, así que asegúrate de que puedes compartirlos. La
carpeta del propio programa se rechaza como sitio.

#### Girar un modelo dentro de Discord (Discord Activity)

Una tarjeta de enlace en Discord es una imagen: Discord solo deja a unos pocos sitios poner algo que se pueda manejar en
un chat. Una Discord Activity es la forma: con el **Application ID** de una aplicación de Discord en **Settings → Discord
Activity**, la página principal del sitio compartido es también la Activity de esa aplicación; ábrela desde el menú de
Activities de Discord en un canal de voz o de texto, elige un modelo y gíralo, acércalo, cambia sus poses y expresiones y ajusta su luz (**Light**) allí.
Configura la aplicación una vez en el Discord Developer Portal: **Activities → URL Mappings**, la raíz `/` a
`<cuenta>.github.io/polylode-models` (sin `https://`); luego **Activities → Settings → Enable Activities**; en
**Installation**, marca User Install y Guild Install. Comparte un modelo otra vez tras poner el ID para que se escriba la
página principal. El sitio sirve sus propias copias del visor 3D y del Embedded App SDK de Discord (con sus licencias):
una Activity no alcanza nada fuera de su sitio.

### Solución de problemas

- **Se abre un aviso o un selector de archivos antes de un escaneo, vista previa o exportación** — falta una herramienta sin la que la conversión no puede funcionar y no estaba donde busca el programa. En Wuthering Waves y Silver Palace es el archivo de claves AES: el aviso explica qué es; elige tu archivo de claves o pega la clave (`0x` y 64 dígitos hexadecimales, o JSON) y se guarda como archivo de claves. En ambos casos se recuerda.
- **«…has not been set» o «…is not there»** en el registro — corrige esa ruta en **Settings**.
- **«This file's size could not be measured»** — el visor no pudo leer la extensión del archivo (por ejemplo, un FBX
  7.5); la vista está en el origen, acerca con la rueda.
- **No se escribe el `.blend`** — indica el ejecutable de Blender en **Settings**.
- **“git push failed” al compartir** — Git no puede subir al repositorio del sitio: inicia sesión en GitHub desde Git (por
  ejemplo con Git Credential Manager) y comprueba que puedes subir desde esa carpeta. **“The site folder's origin is not a
  GitHub repository”** — la carpeta debe ser un clon de un repositorio de GitHub.
- **Otro fallo** — el registro de abajo guarda cada línea que imprimió el escaneo o la exportación.

## Compilar desde el código

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor          # la ventana desde el código
.venv\Scripts\python -m pytest tests                # pruebas
.venv\Scripts\python build.py --dotnet <carpeta de dotnet>   # dist\Polylode\Polylode.exe y su autocomprobación
```

La compilación usa Nuitka (necesita un compilador de C: el de Visual Studio), copia junto al programa AnimeStudio, un runtime de .NET 10
(`--dotnet`, por defecto `DOTNET_ROOT`) y el OpenGL por software, y ejecuta `Polylode.exe --selftest`, que carga todos los conversores, el QML de
la vista previa y un `.glb` real; si falta algo, la compilación falla.

El lector Unreal (para Wuthering Waves y Silver Palace) que trae el programa se compila con `tools/wuwa_cli/build.ps1` (ver su `README.md`) y se pasa a la compilación con `--wuwa-reader`; los flujos de trabajo hacen ambas cosas. `tools/screenshots.py` vuelve a tomar las capturas de arriba con el escaneo y la vista previa de la propia ventana.

## CI/CD

- **CI** (`.github/workflows/ci.yml`) — en cada push y pull request a `main` y `dev`: lint, pruebas y autocomprobación en Windows.
- **Release** (`.github/workflows/release.yml`) — en cada push a `main`: pruebas, compilación con Nuitka con la autocomprobación del programa
  empaquetado y un GitHub Release con el programa comprimido.

El trabajo va a `dev`; `main` es lo que se publica.

## Estructura

```
polylode/extractor/      la ventana, escaneos, trabajos, vista previa, visor, idiomas
polylode/endfield/       Arknights: Endfield — mapas de recursos, conversión, escena FBX
polylode/gf2/            Girls' Frontline 2 — bundles, lista jugable, conversión, horneado de capas oculares
polylode/wuthering_waves/  Wuthering Waves — tablas de roles, ensamblado de modelos de presentación
polylode/silver_palace/    Silver Palace — lectura de archivos, ensamblado de modelos de héroe, conversión de escenas
polylode/interchange/    los escritores de glTF y FBX (sin Blender)
tools/                   scripts de Blender, el icono, la comprobación con el SDK de FBX, el código del lector Unreal (WuWa y Silver Palace), AnimeStudio
tests/                   pytest
docs/                    capturas, notas de herramientas, arquitectura, pendientes, traducciones del README
build.py, main.py        el programa empaquetado
```

## Licencia y contenido

El código de Polylode está bajo la GNU LGPL 2.1 (`LICENSE`); AnimeStudio, que incluye, es MIT (`tools/AnimeStudio/LICENSE`). Polylode no contiene
contenido de ningún juego: convierte archivos de las instalaciones de tu propio equipo, y lo que escribe se queda ahí. Las capturas muestran un modelo convertido desde la instalación del autor. Úsalo solo con juegos que
poseas y respeta sus condiciones.
