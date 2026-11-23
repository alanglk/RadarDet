# RadarDet
Radar obstacle detection based on dynamic occupancy grids


## Objetivos

El objetivo de la práctica consiste en diseño de un algoritmo basado en grid de
ocupación dinámico para identificar obstáculos estáticos sobre la vía de un tranvía,
usando un radar frontal.

Se quiere trabajar con un radar que entrega, cada 50 ms, una nube de puntos con
los ecos del radar. El resultado del algoritmo tiene que ser un grid de ocupación
dinámico con la probabilidad de ocupación de cada una de las celdas, basándose
exclusivamente en los ecos del radar.

En el equipo SAF trabajamos esta línea: percepción confiable, del sensor a la
decisión.


## Requisitos
1. Detectar los objetos estáticos que tienen una dimensión superior a 0,60 × 0,60 × 0,60 m y están ubicados en la vía a una
distancia inferior a 220m utilizando un único radar frontal
2. Analizar los datos que provee el radar, junto con la velocidad y el giro del tranvía.
3. Entregar los objetos detectados en la vía (posición, tamaño y confianza) en menos de 128 ms.
4. Pasar a modo degradado o declarar un error ante fallos del sensor


## Puntos a tratar
1. Viabilidad: Realizar un plan de viabilidad del uso del radar para detectar obstáculos en la vía: capacidades y limitaciones del sensor para el caso de uso planteado por el cliente.
2. Diseño: Realizar el diseño del sistema (hardware/software), e integrar un diagrama pipeline de un ciclo, desde la entrada del radar hasta la lista de objetos, y gestión de los fallos del sensor.
3. Implementación: Implementar el (pseudo) código de un componente del sistema: por ejemplo, la actualización de la probabilidad ocupación de una celda del grid. Justificar la elección del lenguaje de programación seleccionado.
4. Oferta. Plantear como se le ofertaría al cliente la ejecución de este proyecto: redactar el borrador de una oferta con el alcance, plazo, presupuesto.


## Punto de Partida

1. ¿Qué tipo de datos devuelve un Radar? Nube de puntos 3D (cartesiana), rango y ángulo, ecos (doppler)
    Es importante saber cómo se procesan estos datos para saber cómo atajar el problema.

2. Estado del arte sobre los grids dinámicos de ocupación.
    Una matriz de ocupación es sencillo, pero manejar la incertidumbre de un sensor en un sistema en tiempo real y que sea determinista (seguridad por diseño) no lo veo tan claro. Sé que existen sistemas basados en celdas que ocupación que usan filtros de partículas para manejar la incertidumbre, pero necesito documentarme sobre el tema.

3. Por un lado en el enunciado se pone "basándose exclusivamente en los ecos del radar" (objetivos), pero en los requisitos se indica que también existe odometría "junto con la velocidad y el giro del tranvía".
    Aquí entiendo que deberíamos de contemplar las dos opciones: hace un sistema que funcione sólo con los datos del radar y luego ver si lo podemos mejorar con odometría.

4. Mi idea inicial es la de hacer una proyección BEV de los datos del radar y generar un grid top-view 2D. En los requisitos se especifica que el tamaño de las celdas tiene que ser como mínimo de 0.6x0.6x0.6 (3D). Entiendo con esto que el radar devuelve una nube de puntos 3D cartesiana y que este es el tamaño mínimo del voxel para realizar las detecciones de los objetos. Con el dato de la distancia máxima de detección podemos acortar la matriz de ocupación.

5. En el apartado de implementación se especifica que la salida del sistema deberá ser una lista de objetos, por lo que deberemos de distinguir cada instancia en la matriz de ocupación.

6. ¿Cómo detectamos un error en el sistema? ¿Cuál sería el modo "degradado"?


## Plan de Acción

1. Revisión del estado del arte sobre detecciones 3D / 2D / matrices de ocupación con Radar. (Martes).

2. Elaboración del plan de viabilidad. Realizar pruebas simples para valorar cuál puede ser la mejor solución para este caso de uso. (Martes - Miércoles).

3. Diseño simple del pipeline de detección y obtención de datos simulados / dataset de pruebas. (Miércoles).

4. 









