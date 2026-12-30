// The stops of the guided tour, in walking order, and notes on places beside the route.
// Everything here is told by the sources named; where they disagree the text keeps to what they share, and legends are
// called legends. After a change of stops run `node scripts/route.ts`.
import type { Both } from "./language.ts";
import type { Place } from "./places.ts";

export interface Stop {
  /** English name in the list of places. */
  place: string;
  route: boolean;
  text: Both;
  sources: string[];
}

const ES = "https://es.wikipedia.org/wiki/";
const EN = "https://en.wikipedia.org/wiki/";

export const STOPS: Stop[] = [
  {
    place: "Plaza de Armas",
    route: true,
    text: {
      en: "This was Hauqaypata, the great square of the Inca capital, laid out on a drained marsh. It reached as far as today's Plaza Regocijo, with the Saphy river running through it. Inca palaces stood all around, and the colonial town was built on their foundations. Two leaders of the resistance to Spain were put to death here: Túpac Amaru in 1572, and Túpac Amaru II with his wife Micaela Bastidas in 1781. The Inca on the fountain is recent. He was put up in 2011 and set off a long argument.",
      es: "Esta era Hauqaypata, la gran plaza de la capital inca, trazada sobre un pantano desecado. Llegaba hasta la actual Plaza Regocijo y el río Saphy la cruzaba. La rodeaban palacios incas, y sobre sus cimientos se levantó la ciudad colonial. Aquí murieron ejecutados dos líderes de la resistencia contra España: Túpac Amaru en 1572, y Túpac Amaru II junto a su esposa Micaela Bastidas en 1781. El inca de la pileta es reciente: se colocó en 2011 y provocó una larga polémica.",
    },
    sources: [`${ES}Plaza_de_Armas_de_Cusco`, `${EN}T%C3%BApac_Amaru`, `${EN}T%C3%BApac_Amaru_II`, "https://rpp.pe/peru/actualidad/un-inca-en-la-plaza-de-armas-del-cusco-noticia-426301"],
  },
  {
    place: "Cathedral",
    route: true,
    text: {
      en: "The Cathedral stands where the palace of the Inca Viracocha is said to have been. Building began in 1560 and took almost a century: the first services were held in 1654. Part of its stone is said to come from the Inca walls of Sacsayhuamán. One tower holds the María Angola, a huge bell cast in 1659. Legend has it that an Angolan slave threw gold into the molten metal, and gave the bell her name. The Cathedral and its two side churches are the only buildings in this model made from a 3D scan.",
      es: "La Catedral ocupa el lugar donde, según se cuenta, estuvo el palacio del inca Viracocha. Las obras empezaron en 1560 y duraron casi un siglo: el culto comenzó en 1654. Se dice que parte de su piedra procede de los muros incas de Sacsayhuamán. Una de las torres guarda la María Angola, una enorme campana fundida en 1659. Cuenta la leyenda que una esclava angoleña arrojó oro al metal fundido y le dio su nombre. La Catedral y sus dos templos laterales son los únicos edificios de este modelo hechos a partir de un escaneo 3D.",
    },
    sources: [`${ES}Catedral_del_Cusco`, `${EN}Cusco_Cathedral`, "https://www.campaners.com/php/campanapdf.php?numer=9970"],
  },
  {
    place: "Church of El Triunfo",
    route: true,
    text: {
      en: "Cusco's first cathedral stood here, on the site of the Suntur Wasi, an Inca building that rose above the square. The name, \"the Triumph\", recalls 1536, when the Spaniards held out against the army of Manco Inca. They later told that the Virgin and Saint James had appeared to help them. The church you see is younger: it was built between 1729 and 1732. Of its three doors only the middle one is used.",
      es: "Aquí estuvo la primera catedral del Cusco, en el lugar del Suntur Wasi, un edificio inca que dominaba la plaza. Su nombre recuerda el año 1536, cuando los españoles resistieron el cerco del ejército de Manco Inca. Después contaron que la Virgen y Santiago se habían aparecido para ayudarlos. El templo que ves es posterior: se construyó entre 1729 y 1732. De sus tres puertas solo se usa la central.",
    },
    sources: [`${ES}Iglesia_del_Triunfo_(Cusco)`],
  },
  {
    place: "Archbishop's Palace",
    route: true,
    text: {
      en: "The white house rests on the walls of the palace of Inca Roca, the sixth Inca. Cusco's first bishop, Vicente de Valverde, lived here, and later the marquesses of Buenavista. In 1966 it became a museum of religious art. Look for the carved balcony on the corner, and in the lane for the stone doorway with its twisted columns and coats of arms.",
      es: "La casa blanca descansa sobre los muros del palacio de Inca Roca, el sexto inca. Aquí vivió el primer obispo del Cusco, Vicente de Valverde, y más tarde los marqueses de Buenavista. En 1966 se convirtió en museo de arte religioso. Fíjate en el balcón tallado de la esquina y, ya en la calle, en la portada de piedra con columnas salomónicas y escudos.",
    },
    sources: [`${ES}Palacio_arzobispal_del_Cusco`, `${ES}Hatun_Rumiyoq`],
  },
  {
    place: "Twelve-angled stone",
    route: true,
    text: {
      en: "Look at the large stone in front of you: it meets its neighbours in twelve corners, and no mortar holds them together. It is not the only Inca stone with so many angles, but it is the most famous. The lane is called Hatunrumiyoc, \"the one with the big stone\". In February 2025 a man struck it with a hammer and broke off several pieces. In this model its place along the wall is only approximate.",
      es: "Mira la piedra grande que tienes delante: encaja con sus vecinas en doce ángulos, sin argamasa. No es la única piedra inca con tantos ángulos, pero sí la más famosa. La calle se llama Hatunrumiyoc, «la que tiene la piedra grande». En febrero de 2025 un hombre la golpeó con un martillo y le arrancó varios fragmentos. En este modelo su posición a lo largo del muro es solo aproximada.",
    },
    sources: [`${ES}Piedra_de_los_doce_%C3%A1ngulos`, `${EN}Twelve-angled_stone`, `${ES}Hatun_Rumiyoq`],
  },
  {
    place: "Chapel of San Antonio Abad",
    route: true,
    text: {
      en: "This chapel belonged to the seminary of San Antonio Abad, founded in 1598 to train priests. In 1692 it was also given a university. The first buildings are said to have fallen in the earthquake of 1650, and the chapel to date from the rebuilding. The seminary moved out in 1965. Since 1995 its cloisters, a little further up the street, have been a hotel.",
      es: "Esta capilla perteneció al seminario de San Antonio Abad, fundado en 1598 para formar sacerdotes. En 1692 se le sumó una universidad. Se dice que los primeros edificios cayeron en el terremoto de 1650 y que la capilla nació de la reconstrucción. El seminario se trasladó en 1965. Desde 1995 sus claustros, a pocos pasos por la misma calle, son un hotel.",
    },
    sources: [`${ES}Seminario_de_San_Antonio_Abad`, `${ES}Belmond_Hotel_Monasterio`],
  },
  {
    place: "Palacio Nazarenas",
    route: true,
    text: {
      en: "Tradition places the Yachaywasi, the school of the Incas, on this square. The house is also called Casa de las Sierpes, \"house of the serpents\", after the snakes carved on its Inca stones. In the 18th century it passed to the religious women who gave the square its name, the Nazarenas. The earthquake of 1950 brought down the bell tower above the gate. Today the house is a hotel.",
      es: "La tradición sitúa en esta plazoleta el Yachaywasi, la escuela de los incas. La casa se conoce también como Casa de las Sierpes, por las serpientes talladas en sus piedras incas. En el siglo XVIII pasó a las religiosas que dieron nombre a la plazoleta, las Nazarenas. El terremoto de 1950 derribó el campanario que se alzaba sobre la portada. Hoy la casa es un hotel.",
    },
    sources: [`${ES}Casa_de_las_Sierpes`, `${ES}Plazoleta_de_las_Nazarenas`],
  },
  {
    place: "Inca Museum",
    route: true,
    text: {
      en: "This is the Casa del Almirante, the admiral's house, named after Francisco Alderete Maldonado, who owned it in the early 17th century. The Inca Huáscar is said to have lived on this spot. The family's coats of arms are carved above the great doorway. The earthquake of 1950 damaged the house. Today it holds the university's Museo Inka, with painted wooden cups, textiles, mummies and gold work.",
      es: "Esta es la Casa del Almirante, llamada así por Francisco Alderete Maldonado, su dueño a comienzos del siglo XVII. Se dice que en este lugar vivió el inca Huáscar. Sobre la gran portada están tallados los escudos de la familia. El terremoto de 1950 dañó la casa. Hoy alberga el Museo Inka de la universidad, con queros, tejidos, momias y orfebrería.",
    },
    sources: [`${ES}Casa_del_Almirante_(Cuzco)`, `${ES}Museo_Inka`],
  },
  {
    place: "Church of the Holy Family",
    route: true,
    text: {
      en: "The city's first cemetery lay here, beside the Cathedral. The church was begun in 1723, but the work stopped when its architect died, and it was finished only in 1735. In Cusco it is also called Jesús, María y José. Unlike many buildings of the city it came through the earthquake of 1950 unharmed.",
      es: "Aquí estuvo el primer cementerio de la ciudad, junto a la Catedral. La iglesia se empezó en 1723, pero la obra se detuvo al morir su arquitecto y no se terminó hasta 1735. También se la conoce como Jesús, María y José. A diferencia de muchos edificios de la ciudad, salió ilesa del terremoto de 1950.",
    },
    sources: [`${ES}Iglesia_de_Jes%C3%BAs,_Mar%C3%ADa_y_Jos%C3%A9_(Cusco)`],
  },
  {
    place: "City Hall",
    route: true,
    text: {
      en: "Plaza Regocijo was once Kusipata, a part of the great Inca square. In 1555 the Spanish governor allowed houses to be built in between, and one square became two. The town council has met on this side since the 1560s. The front of the present building bears the date 1848. Its arches are said to come from the cloister of San Agustín, ruined by cannon fire some years before.",
      es: "La Plaza Regocijo fue Kusipata, una parte de la gran plaza inca. En 1555 el corregidor permitió construir casas en medio, y de una plaza salieron dos. El cabildo se reúne en este lado desde la década de 1560. La fachada del edificio actual lleva la fecha de 1848. Se dice que sus arcos proceden del claustro de San Agustín, destruido a cañonazos unos años antes.",
    },
    sources: [`${ES}Plaza_Regocijo`, `${ES}Palacio_del_Cabildo_de_Cuzco`],
  },
  {
    place: "Casa Garcilaso",
    route: true,
    text: {
      en: "Captain Sebastián Garcilaso de la Vega lived here with the Inca princess Isabel Chimpu Ocllo. Their son, born in Cusco in 1539, called himself the Inca Garcilaso de la Vega. From Spain he told Europe the history of his mother's people in his \"Royal Commentaries\" of 1609. Repairs after the earthquake of 1950 brought an Inca wall in the front to light. Today the house is the Regional Historical Museum.",
      es: "Aquí vivió el capitán Sebastián Garcilaso de la Vega con la princesa inca Isabel Chimpu Ocllo. Su hijo, nacido en el Cusco en 1539, se hizo llamar Inca Garcilaso de la Vega. Desde España contó a Europa la historia del pueblo de su madre en los «Comentarios reales» de 1609. Las obras posteriores al terremoto de 1950 sacaron a la luz un muro inca en la fachada. Hoy la casa es el Museo Histórico Regional.",
    },
    sources: [`${ES}Casa_de_Garcilaso_de_la_Vega`, `${ES}Inca_Garcilaso_de_la_Vega`],
  },
  {
    place: "Church of La Merced",
    route: true,
    text: {
      en: "The Mercedarian friars came to Cusco with the first Spaniards. Their first church fell in the earthquake of 1650. This one was built between 1651 and 1670, and the tower was finished in 1696. Conquistadors who had fought each other lie buried here: Diego de Almagro and his son, and Gonzalo Pizarro. The convent keeps a famous gold monstrance set with pearls and precious stones.",
      es: "Los mercedarios llegaron al Cusco con los primeros españoles. Su primera iglesia cayó en el terremoto de 1650. Esta se construyó entre 1651 y 1670, y la torre se terminó en 1696. Aquí están enterrados conquistadores que lucharon entre sí: Diego de Almagro y su hijo, y Gonzalo Pizarro. El convento guarda una famosa custodia de oro con perlas y piedras preciosas.",
    },
    sources: [`${ES}Iglesia_de_la_Merced_(Cusco)`],
  },
  {
    place: "Church of the Society of Jesus",
    route: true,
    text: {
      en: "The Jesuits built their church on the site of Amarukancha, \"the house of the serpent\", palace of the Inca Huayna Cápac. The earthquake of 1650 ruined it. The new one was built from 1651 to 1668. Its plans were so bold that a written protest reached the viceroy: a church like this, so close by, would take dignity from the Cathedral. The viceroy decided for the Jesuits. In the earthquake of 1950 the east tower collapsed, and the church was restored.",
      es: "Los jesuitas levantaron su iglesia donde estuvo Amarukancha, «la casa de la serpiente», palacio del inca Huayna Cápac. El terremoto de 1650 la arruinó. La nueva se construyó entre 1651 y 1668. Sus planos eran tan atrevidos que llegó al virrey una protesta escrita: una iglesia así, tan cerca, restaría dignidad a la Catedral. El virrey dio la razón a los jesuitas. En el terremoto de 1950 se derrumbó la torre oriental, y la iglesia fue restaurada.",
    },
    sources: [`${ES}Iglesia_de_la_Compa%C3%B1%C3%ADa_de_Jes%C3%BAs_(Cusco)`, `${ES}Amarucancha`],
  },
  {
    place: "Loreto",
    route: true,
    text: {
      en: "The Incas called this lane Intik'ijllu, \"street of the sun\". On one side stood Amarukancha, on the other the Acllawasi, the house of the chosen women, who wove fine cloth and brewed maize beer. Inca walls still line the lane. In reality it is narrower than in this model, only about four and a half metres wide.",
      es: "Los incas llamaban a este callejón Intik'ijllu, «calle del sol». A un lado estaba Amarukancha; al otro, el Acllawasi, la casa de las escogidas, que tejían ropa fina y preparaban chicha. Los muros incas siguen bordeando la calle. En la realidad es más estrecha que en este modelo: mide apenas unos cuatro metros y medio de ancho.",
    },
    sources: [`${ES}Calle_Loreto`, `${ES}Amarucancha`, `${EN}Aclla`],
  },
  {
    place: "Church of Santa Catalina",
    route: true,
    text: {
      en: "Where the chosen women of the Inca had lived, Dominican nuns moved in: the bishop bought the site for them, and the convent opened in 1605. One of the first novices was Melchora Clara Coya, a great-granddaughter of the Inca Huayna Cápac. After the earthquake of 1650 everything had to be rebuilt, which took until about 1669. Part of the convent has been a museum since 1975.",
      es: "Donde habían vivido las escogidas del inca se instalaron monjas dominicas: el obispo compró el solar para ellas y el convento abrió en 1605. Una de las primeras novicias fue Melchora Clara Coya, bisnieta del inca Huayna Cápac. Tras el terremoto de 1650 hubo que reconstruirlo todo, y las obras duraron hasta alrededor de 1669. Una parte del convento es museo desde 1975.",
    },
    sources: [`${ES}Iglesia_de_Santa_Catalina_(Cusco)`],
  },
  {
    place: "Casa Concha",
    route: true,
    text: {
      en: "The house of the Concha family, built around 1710, stands on the site of the palace of the Inca Túpac Yupanqui. Its long carved balcony hangs over a much older stone wall. For many years it was a police station. Since 2011 it has shown the finds from Machu Picchu that Hiram Bingham took to Yale University from 1912 and that Yale returned to Peru. This is the last stop: from here every street is yours.",
      es: "La casa de la familia Concha, construida hacia 1710, se alza donde estuvo el palacio del inca Túpac Yupanqui. Su largo balcón tallado cuelga sobre un muro de piedra mucho más antiguo. Durante muchos años fue comisaría. Desde 2011 muestra las piezas de Machu Picchu que Hiram Bingham llevó a la Universidad de Yale a partir de 1912 y que Yale devolvió al Perú. Es la última parada: desde aquí, todas las calles son tuyas.",
    },
    sources: [`${EN}Casa_Concha`, `${EN}Peru%E2%80%93Yale_University_dispute`, "https://news.yale.edu/2015/06/04/peru-yale-partnership-future-machu-picchu-artifacts"],
  },
  {
    place: "Museum of Pre-Columbian Art",
    route: false,
    text: {
      en: "Cusco's first convent of Santa Clara stood here from 1558 until the 1620s. Later it was the house of the Cabrera family, whose coat of arms is carved above the door. The earthquakes of 1650 and 1950 both damaged it badly. Since 2003 it has been a museum, with works from the Museo Larco in Lima.",
      es: "Aquí estuvo, desde 1558 hasta la década de 1620, el primer convento de Santa Clara del Cusco. Después fue la casa de la familia Cabrera, cuyo escudo está tallado sobre la puerta. Los terremotos de 1650 y de 1950 la dañaron gravemente. Desde 2003 es museo, con obras del Museo Larco de Lima.",
    },
    sources: [`${ES}Casa_Cabrera_(Cuzco)`, `${ES}Museo_de_Arte_Precolombino_(Per%C3%BA)`],
  },
  {
    place: "Church of Santa Teresa",
    route: false,
    text: {
      en: "The church of the Carmelite nuns was begun in March 1673 and blessed in October 1676, unusually fast for its time. Bishop Manuel de Mollinedo, who blessed it, is buried inside. Two bell gables crown the stone front, and the arms of the order are carved at the doorway. The nuns still live here in seclusion.",
      es: "La iglesia de las carmelitas descalzas se empezó en marzo de 1673 y se bendijo en octubre de 1676, muy rápido para su época. El obispo Manuel de Mollinedo, que la bendijo, está enterrado dentro. Dos espadañas coronan la fachada de piedra y el escudo de la orden está tallado en la portada. Las monjas siguen viviendo aquí en clausura.",
    },
    sources: [`${ES}Convento_de_Santa_Teresa`],
  },
  {
    place: "Palace of Justice",
    route: false,
    text: {
      en: "The city's prison stood here until the earthquake of 1950 destroyed much of it. Túpac Amaru II is said to have been held on this site before his execution in 1781. The courts moved into the new building in 1957, when it was opened by President Manuel Prado.",
      es: "Aquí estuvo la cárcel de la ciudad, hasta que el terremoto de 1950 destruyó gran parte de ella. Se dice que en este lugar estuvo preso Túpac Amaru II antes de su ejecución en 1781. Los tribunales ocupan el edificio actual desde 1957, cuando lo inauguró el presidente Manuel Prado.",
    },
    sources: [`${ES}Palacio_de_Justicia_de_Cusco`],
  },
];

export function spotOf(stop: Stop, places: Place[]): Place {
  const place = places.find((p) => p.name === stop.place);
  if (!place) throw new Error(`no place called ${stop.place}`);
  return place;
}
