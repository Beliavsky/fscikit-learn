program csc_standard
 use sklearn,only:dp,standard_scaler,csc_matrix,csr_matrix,csc_from_arrays,csc_from_csr
 implicit none
 type(standard_scaler)::model
 type(csc_matrix)::x
 type(csr_matrix)::z,back
 model%with_mean=.false.
 x=csc_from_arrays(4,3,[1,2,3,5],[1,1,1,2],[8._dp,1._dp,2._dp,5._dp])
 z=model%fit_transform(x)
 if(any(model%mean_/=[2._dp,.25_dp,1.75_dp]).or.any(model%var_/=[12._dp,.1875_dp,4.1875_dp]))error stop 'CSC StandardScaler fit'
 print *,'CSC StandardScaler means:',model%mean_
 call model%partial_fit(x,sample_weight=1._dp)
 if(any(model%n_samples_seen_/=8))error stop 'CSC StandardScaler partial fit'
 print *,'CSC StandardScaler counts:',model%n_samples_seen_
 back=model%inverse_transform(csc_from_csr(z))
 if(any(abs(back%data-x%data)>1.e-13_dp))error stop 'CSC StandardScaler inverse'
end program
