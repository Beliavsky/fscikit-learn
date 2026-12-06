program svm_class_weight
 use sklearn,only:dp,svc,class_weight_map
 implicit none
 type(svc)::model
 type(class_weight_map)::mapping
 real(dp)::x(8,1)
 integer::y(8),i
 y=[-7,-7,-7,-7,-7,-7,11,11]
 do i=1,8
  x(i,1)=real(i,dp)
 end do
 mapping%labels=[-7,11];mapping%weights=[1._dp,3._dp]
 call model%set_class_weight(mapping);call model%fit(x,y)
 print *,'Persistent SVC class weights:',model%class_weight_
end program
