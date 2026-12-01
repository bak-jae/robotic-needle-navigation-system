# Connect an ultrasound stream to Needle Navigation

1. Start the PLUS image stream on the acquisition PC with the [bundled XML](../config/PlusDeviceSet_Server_TelemedVideoCapture_512Canvas_40p9mm_Isotropic.xml).
2. In **OpenIGTLinkIF**, create a client connector. Enter the sender address and the listening port configured in the XML, then activate the connector.
3. In **Data**, confirm the incoming scalar volume updates. Open **Needle Navigation** and select that node under **Input ultrasound volume**. The module looks for `Image_Reference` by default.

The module projects the input volume along its slice axis. Each output pixel takes the maximum intensity at that location across the input slices. Slicer publishes the projection to the tracker and uses the input geometry to display the returned tip in Yellow.
